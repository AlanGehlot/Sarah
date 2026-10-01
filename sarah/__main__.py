"""Command line.

  python -m sarah download              fetch BERT + corpora (once)
  python -m sarah build                 steps 1-4: base -> read -> group -> meanings + rules
  python -m sarah refit [--fresh]       re-form meanings from memory without re-reading
  python -m sarah learn --rounds 6      steps 5-6: self-correct and self-edit, round by round
  python -m sarah evaluate              measure against gold data and unseen text, write report
  python -m sarah all --rounds 6        everything above
  python -m sarah read "He died of cold in the night."   [--learn]
  python -m sarah write "He died {cause} cold {time} night."
  python -m sarah edit policy.merge_similarity 0.9 --reason "..."   (you can edit anything too)
"""
import argparse
import json
import sys

from .paths import OUTPUT


def cmd_build(args):
    from .learn import build
    from .report import changelog, meaning_map
    from .selfcorrect import novel_thresholds
    kb, memory, seed_raw = build()
    novel_thresholds(kb, memory, sorted(kb.words()))
    kb.save()
    meaning_map(kb)
    changelog(kb)


def cmd_refit(args):
    """Re-form all meanings and rules from what is already in memory (no re-reading)."""
    from .kb import KB
    from .learn import fit_words, finalize, load_state, log
    from .report import changelog, meaning_map
    from .selfcorrect import novel_thresholds
    kb, memory, seed_raw = load_state()
    if args.fresh:
        old = kb
        kb = KB.from_seed()
        for w, e in kb.data["words"].items():
            e["freq"] = old.data["words"].get(w, {}).get("freq", 0)
        kb.data["stats"] = old.data.get("stats", {})
        kb.data["stream_pos"] = old.data.get("stream_pos", 0)  # sentences already read stay read
        for it in memory.items.values():
            it["labels"] = [None] * len(it["labels"])
    words = sorted(kb.words())
    new = fit_words(kb, memory, seed_raw, words)
    finalize(kb, memory, words, new)
    novel_thresholds(kb, memory, words)
    kb.edit("refit", "kb", f"re-formed meanings of {len(words)} words from memory", actor="learner")
    kb.save()
    memory.save()
    meaning_map(kb)
    changelog(kb)
    log(f"refit done: {len(new)} new meanings")


def _trajectory_point(kb, enc, memory, seed_raw, probe, kept=None):
    from .evaluate import eval_streusle
    from .meta import objective
    st = eval_streusle(kb, enc, memory, seed_raw)["summary"]
    return {"round": kb.data["round"], "objective": round(objective(kb, probe), 4),
            "acc_ours": st.get("acc_ours"), "b3_ours": st.get("b3_ours"), "kept": kept}


def cmd_learn(args):
    from .corpus import load_corpus
    from .encoder import Encoder
    from .learn import load_state, log
    from .meta import build_probe, meta_step, objective_common, objective
    from .report import changelog, meaning_map
    from .selfcorrect import run_round
    kb, memory, seed_raw = load_state()
    enc = Encoder()
    rows = load_corpus()
    probe = build_probe(kb, enc, rows, part="probe")
    traj_path = OUTPUT / "trajectory.json"
    traj = json.loads(traj_path.read_text()) if traj_path.exists() and kb.data["round"] > 0 else []
    if not traj:
        traj.append(_trajectory_point(kb, enc, memory, seed_raw, probe))
    from .meta import word_scores
    judge = lambda k: word_scores(k, probe)
    for _ in range(args.rounds):
        run_round(kb, memory, seed_raw, enc, rows, objective_fn=judge)
        kept = None
        if not args.no_meta:
            kept = meta_step(kb, memory, seed_raw, probe)["kept"]
        traj.append(_trajectory_point(kb, enc, memory, seed_raw, probe, kept))
        log(f"trajectory: {traj[-1]}")
        kb.save()
        memory.save()
        traj_path.write_text(json.dumps(traj, indent=1))
        meaning_map(kb)
        changelog(kb)


def cmd_evaluate(args):
    from .corpus import load_corpus
    from .encoder import Encoder
    from .evaluate import eval_heldout, eval_streusle
    from .learn import load_state, log
    from .report import changelog, meaning_map, report
    kb, memory, seed_raw = load_state()
    enc = Encoder()
    rows = load_corpus()
    log("evaluating on STREUSLE gold meanings")
    st = eval_streusle(kb, enc, memory, seed_raw)
    log(f"STREUSLE: {st['summary']}")
    log("evaluating on unseen test sentences")
    ho = eval_heldout(kb, enc, rows, n_restore=args.restore)
    log(f"held-out: { {k: v for k, v in ho.items() if k != 'restore_examples'} }")
    traj_path = OUTPUT / "trajectory.json"
    results = {"streusle": {"summary": st["summary"],
                            "words": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                                      for r in st["words"]]},
               "heldout": ho,
               "trajectory": json.loads(traj_path.read_text()) if traj_path.exists() else []}
    (OUTPUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
    report(kb, results)
    meaning_map(kb)
    changelog(kb)


def cmd_read(args):
    from .encoder import Encoder
    from .learn import Memory
    from .kb import KB
    from .reader import Reader, format_reading
    kb = KB.load()
    memory = Memory.load() if args.learn else None
    r = Reader(kb, Encoder(), memory)
    for s in args.sentences:
        res = r.read(s, learn=args.learn)
        print(json.dumps(res, indent=1) if args.json else format_reading(res))
        print()
    if args.learn:
        kb.edit("read", "kb", f"read {len(args.sentences)} sentence(s) and updated evidence", actor="reader")
        kb.save()
        memory.save()


def cmd_write(args):
    from .encoder import Encoder
    from .kb import KB
    from .reader import format_reading
    from .writer import Writer
    kb = KB.load()
    w = Writer(kb, Encoder())
    for t in args.texts:
        res = w.write(t, insert=not args.no_insert)
        print(res["text"])
        for c in res["choices"]:
            lab = f" for meaning {c['label']}" if c["label"] else ""
            pl = f" (P={c['p_label']})" if c["p_label"] is not None else ""
            print(f"  {c['slot']}: chose '{c['chosen']}'{lab}{pl}; alternatives {c['alternatives']}")
        if res["inserted"]:
            print(f"  inserted: {res['inserted']}")
        if args.explain:
            print(format_reading(res["reading"]))
        print()


def cmd_edit(args):
    from .kb import KB
    kb = KB.load()
    try:
        value = json.loads(args.value)
    except json.JSONDecodeError:
        value = args.value
    kb.set(args.path, value, args.reason or "edited by a person", actor="human")
    kb.save()
    print(f"{args.path} = {json.dumps(value)}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sarah", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    sub.add_parser("build")
    p = sub.add_parser("refit")
    p.add_argument("--fresh", action="store_true", help="start again from the base meanings")
    p = sub.add_parser("learn")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--no-meta", action="store_true")
    p = sub.add_parser("evaluate")
    p.add_argument("--restore", type=int, default=40)
    p = sub.add_parser("all")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--no-meta", action="store_true")
    p.add_argument("--restore", type=int, default=40)
    p = sub.add_parser("read")
    p.add_argument("sentences", nargs="+")
    p.add_argument("--learn", action="store_true")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("write")
    p.add_argument("texts", nargs="+")
    p.add_argument("--no-insert", action="store_true")
    p.add_argument("--explain", action="store_true")
    p = sub.add_parser("edit")
    p.add_argument("path")
    p.add_argument("value")
    p.add_argument("--reason")
    args = ap.parse_args(argv)
    if args.cmd == "download":
        from .download import main as dl
        dl()
    elif args.cmd == "build":
        cmd_build(args)
    elif args.cmd == "refit":
        cmd_refit(args)
    elif args.cmd == "learn":
        cmd_learn(args)
    elif args.cmd == "evaluate":
        cmd_evaluate(args)
    elif args.cmd == "all":
        from .download import main as dl
        dl()
        cmd_build(args)
        cmd_learn(args)
        cmd_evaluate(args)
    elif args.cmd == "read":
        cmd_read(args)
    elif args.cmd == "write":
        cmd_write(args)
    elif args.cmd == "edit":
        cmd_edit(args)


if __name__ == "__main__":
    sys.exit(main())
