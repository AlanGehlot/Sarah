"""Write what the AI knows (and how it changed) to readable files."""
import json
from collections import Counter

from .paths import OUTPUT
from .rules import rule_text


def meaning_map(kb, path=None):
    path = path or OUTPUT / "meaning_map.md"
    words = kb.data["words"]
    active = {w: e for w, e in words.items() if e["active"]}
    n_s = sum(1 for e in active.values() for s in e["senses"].values() if s["active"])
    lines = [
        "# Sarah's meaning map of English function words",
        "",
        f"Round {kb.data['round']}. {len(active)} active function words "
        f"({len(words) - len(active)} removed by the AI), {n_s} active meanings.",
        "Generated from `output/kb/kb.json`; everything here was learned or revised by the AI and can change.",
        "",
        "Legend: **label** (shared meaning type) - name - confidence (0-1, how far rules and vectors agree on "
        "unseen text) - support (uses in memory) - origin (base / discovered).",
        "",
    ]
    groups = {}
    for w, e in sorted(words.items()):
        groups.setdefault(e.get("group", "other"), []).append(w)
    for g, ws in groups.items():
        lines += [f"## {g.replace('_', ' ').title()}", ""]
        for w in ws:
            e = words[w]
            status = "" if e["active"] else " *(removed from the base by the AI)*"
            lines.append(f"### {w}{status}")
            lines.append(f"forms: {', '.join(e['forms'])} | categories: {', '.join(e['categories'])} | "
                         f"corpus frequency: {e.get('freq', 0)}")
            lines.append("")
            for k, s in sorted(e["senses"].items(), key=lambda x: -x[1]["support"]):
                mark = "" if s["active"] else " ~~inactive~~"
                origin = "base" if s["origin"] == "seed" else s["origin"]
                lines.append(f"- **{s['label']}** - {s['name']}{mark} - conf {s['confidence']:.2f} - "
                             f"support {s['support']} - {origin}")
                if s["gloss"]:
                    lines.append(f"  - {s['gloss']}")
                for ex in s.get("examples", [])[:2]:
                    lines.append(f"  - e.g. \"{ex}\"")
            if e["rules"]:
                lines.append("")
                lines.append("  Rules:")
                for r in e["rules"]:
                    nm = e["senses"].get(r["sense"], {}).get("name", r["sense"])
                    lines.append(f"  - {rule_text(w, r, nm)} (conf {r['confidence']:.2f}, "
                                 f"{int(r['alpha'])} agree / {int(r['beta'])} against)")
                lines.append(f"  - otherwise: {e['senses'].get(e['default'], {}).get('name', e['default'])}")
            lines.append("")
    path.write_text("\n".join(lines))
    return path


def changelog(kb, path=None):
    path = path or OUTPUT / "changelog.md"
    kinds = Counter(e["kind"] for e in kb.log)
    lines = ["# What the AI changed about itself", "",
             "Every edit the AI made to its own knowledge or machinery, with its reason. "
             "Counts: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()), ""]
    for e in kb.log:
        if e["kind"] in ("set",) and e["actor"] == "trial":
            continue
        extra = ""
        if "old" in e and "new" in e:
            extra = f" ({json.dumps(e['old'])} -> {json.dumps(e['new'])})"
        lines.append(f"- r{e['round']} [{e['actor']}] **{e['kind']}** `{e['target']}`{extra}: {e['reason']}")
    path.write_text("\n".join(lines))
    return path


def fmt(x):
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def report(kb, results, path=None):
    path = path or OUTPUT / "report.md"
    words = kb.data["words"]
    active = {w: e for w, e in words.items() if e["active"]}
    senses = [s for e in active.values() for s in e["senses"].values() if s["active"]]
    kinds = Counter(e["kind"] for e in kb.log if e["actor"] != "trial")
    L = ["# Sarah - run report", ""]
    L += ["## What it knows", "",
          f"- function words in the base at start: {sum(1 for e in words.values() if e['origin'] == 'seed')}",
          f"- function words active now: {len(active)} "
          f"(added by the AI: {sum(1 for e in words.values() if e['origin'] == 'discovered')}, "
          f"removed by the AI: {sum(1 for e in words.values() if not e['active'])})",
          f"- active meanings: {len(senses)} (from the base: {sum(1 for s in senses if s['origin'] == 'seed')}, "
          f"discovered: {sum(1 for s in senses if s['origin'] != 'seed')})",
          f"- rules: {sum(len(e['rules']) for e in active.values())}",
          f"- self-correction rounds: {kb.data['round']}",
          f"- edits it made to itself: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()),
          f"- current encoder layer weights (layers {kb.data['encoder']['stored_layers']}): "
          f"{kb.data['encoder']['layer_weights']}, adapter: {kb.data['encoder'].get('adapter')}",
          f"- checks: " + ", ".join(f"{c['name']}={'on' if c['enabled'] else 'off'}" for c in kb.data["checks"]),
          ""]
    st = results.get("streusle", {}).get("summary")
    if st:
        L += ["## Against human gold meanings (STREUSLE, never trained on)", "",
              f"Test half: {st['words']} words with 10+ uses, {st['uses']} uses with gold SNACS labels. "
              "(The other half was used to make design choices.)", "",
              "| measure | value |", "|---|---|",
              f"| meaning label accuracy - Sarah | {fmt(st['acc_ours'])} |",
              f"| meaning label accuracy - base meanings only (no reading) | {fmt(st['acc_base_only'])} |",
              f"| meaning label accuracy - Sarah's most common meaning per word | {fmt(st['acc_mfs_ours'])} |",
              f"| meaning label accuracy - gold most-frequent label per word (oracle) | {fmt(st['acc_mfs_gold'])} |",
              f"| meaning label accuracy - supervised BERT+kNN on gold (ceiling) | {fmt(st['acc_knn_supervised'])} |",
              f"| grouping B-cubed F1 - Sarah | {fmt(st['b3_ours'])} |",
              f"| grouping B-cubed F1 - one cluster per word | {fmt(st['b3_one_cluster'])} |",
              f"| grouping B-cubed F1 - plain k-means | {fmt(st['b3_kmeans'])} |",
              f"| grouping B-cubed F1 - base meanings only | {fmt(st['b3_base_only'])} |",
              ]
        if "write_bert_only" in st:
            L += [f"| writing: given gold meaning, write the preposition - BERT alone | {fmt(st['write_bert_only'])} |",
                  f"| writing: given gold meaning, write the preposition - BERT + Sarah's map | {fmt(st['write_with_map'])} |"]
        L += [""]
    ho = results.get("heldout")
    if ho:
        L += ["## On unseen test sentences", "",
              "| measure | value |", "|---|---|",
              f"| rules and vectors agree | {fmt(ho['agreement'])} |",
              f"| separation margin | {fmt(ho['separation'])} |",
              f"| write the word back given its meaning - BERT alone | {fmt(ho['writing_bert_only'])} |",
              f"| write the word back given its meaning - BERT + map | {fmt(ho['writing_with_map'])} |",
              f"| restore removed function words - precision / recall / F1 | "
              f"{fmt(ho['restore_precision'])} / {fmt(ho['restore_recall'])} / {fmt(ho['restore_f1'])} |", ""]
        for ex in ho.get("restore_examples", [])[:4]:
            L += [f"- original: {ex['original']}", f"  - given: `{ex['skeleton']}`",
                  f"  - Sarah wrote: {ex['restored']}"]
        L += [""]
    hist = kb.data.get("history", [])
    if hist:
        L += ["## Rounds", "", "| round | sentences | uses | agree | contradict | novel | rules revised | "
              "re-fitted words | new meanings | seconds |", "|---|---|---|---|---|---|---|---|---|---|"]
        for h in hist:
            L.append(f"| {h['round']} | {h['sentences']} | {h['uses']} | {h.get('agree', 0)} | "
                     f"{h.get('contradict', 0)} | {h.get('novel', 0)} | {h.get('rules_revised', 0)} | "
                     f"{h.get('refit_words', 0)} | {h.get('new_senses', 0)} | {h['seconds']} |")
        L += [""]
    tr = results.get("trajectory")
    if tr:
        L += ["## Score after each round", "",
              "| round | self-score (probe) | STREUSLE label acc | STREUSLE B-cubed | self-edit kept |",
              "|---|---|---|---|---|"]
        for t in tr:
            L.append(f"| {t['round']} | {fmt(t.get('objective'))} | {fmt(t.get('acc_ours'))} | "
                     f"{fmt(t.get('b3_ours'))} | {t.get('kept') or '-'} |")
        L += [""]
    interesting = [e for e in kb.log if e["kind"] in ("new_sense", "relabel", "remove_word", "add_word", "merge",
                                                       "disable_check", "undo_check", "add_category")
                   or (e["kind"] == "set" and e["actor"] == "self-edit")]
    if interesting:
        L += ["## Some of the edits it made to itself", ""]
        for e in interesting[:60]:
            L.append(f"- r{e['round']} **{e['kind']}** `{e['target']}`: {e['reason']}")
        L += ["", "Full list: `output/changelog.md`.", ""]
    path.write_text("\n".join(L))
    return path
