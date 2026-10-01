"""Step 5: self-correct over time.

Each round the AI reads sentences it has never seen and checks them against
everything it already knows:
  * vectors vs rules: when both are confident and agree, confidence rises;
    contradictions lower it; rules that fall too low are re-learned or deleted.
  * novelty: uses that fit no known meaning pile up; once enough exist the word
    is re-fitted and a new meaning may be born (or two may merge).
  * label consistency across words: a meaning labelled "Time" must behave like
    "Time" does for the other words; if it clearly behaves like another label,
    it is relabelled - including meanings that came from the base.
  * lexicon audit: words that hardly ever act as function words leave the base;
    frequent words that behave like function words join it.
  * structure audit: a word's categories must match the structures it forms.
Each global check's edits are only kept if the AI's own held-out score does
not get worse; checks that keep failing lose trust and get switched off.
"""
import random
import time
from collections import Counter, defaultdict

import numpy as np

from .features import pos_tags
from .learn import (CONTENT_TAGS, Memory, encode_occurrences, expected_tags, find_occurrences, finalize, fit_words,
                    gen_profile, cos_dict, learn_word_rules, log, represent, sense_profiles)
from .meta import objective
from .rules import predict
from .senses import unit
from .text import SpanFinder, tokenize

CLOSED_TAGS = {"IN": "preposition", "DT": "determiner", "CC": "coordinator", "MD": "modal", "PRP": "pronoun",
               "PRP$": "possessive_determiner", "WDT": "relative", "WP": "relative", "WP$": "relative",
               "WRB": "interrogative", "RP": "particle", "EX": "existential", "PDT": "determiner", "TO": "preposition"}
TAG_CATEGORY = {"RP": "particle", "CC": "coordinator", "WDT": "relative", "WP": "relative", "DT": "determiner",
                "MD": "modal", "PRP": "pronoun", "EX": "existential", "UH": "interjection"}


def novel_thresholds(kb, memory, words):
    q = kb.policy["novel_quantile"]
    for w in words:
        it = memory.items.get(w)
        e = kb.data["words"][w]
        if not it or len(it["raw"]) < 10:
            continue
        X = unit(represent(kb, memory.raw(w)) - kb.arrays[f"m|{w}"])
        keys = list(kb.senses(w))
        C = np.stack([kb.centroid(w, k) for k in keys])
        e["novel_threshold"] = round(float(np.quantile((X @ C.T).max(1), q)), 4)


def assign(kb, word, raw):
    """Vector decision: (keys, best index, best sim, second sim)."""
    keys = [k for k in kb.senses(word) if kb.centroid(word, k) is not None]
    X = unit(represent(kb, raw) - kb.arrays[f"m|{word}"])
    C = np.stack([kb.centroid(word, k) for k in keys])
    S = X @ C.T
    order = np.argsort(-S, axis=1)
    best = order[:, 0]
    top1 = S[np.arange(len(S)), best]
    top2 = S[np.arange(len(S)), order[:, 1]] if len(keys) > 1 else np.full(len(S), -1.0)
    return keys, best, top1, top2, X


def run_round(kb, memory, seed_raw, enc, rows, objective_fn=None):
    t0 = time.time()
    p = kb.policy
    kb.data["round"] += 1
    rnd = kb.data["round"]
    rng = random.Random(rnd)
    log(f"=== round {rnd} ===")

    # ---- read new text --------------------------------------------------------
    stream = [r for r in rows if r["pool"] == "stream"]
    start = kb.data.get("stream_pos", 0)
    batch = stream[start:start + p["round_sentences"]]
    kb.data["stream_pos"] = start + len(batch)
    finder = SpanFinder(kb.form_map())
    found = find_occurrences(batch, finder, Counter(), p["round_cap_per_word"])
    by_word = defaultdict(list)
    for w, raw, feats, text in encode_occurrences(enc, found, verbose=False):
        by_word[w].append((raw, feats, text))
    n_occ = sum(len(v) for v in by_word.values())
    log(f"read {len(batch)} new sentences: {n_occ} uses of {len(by_word)} words")

    # ---- check every use against what is known ----------------------------------
    stats = Counter()
    refit = set()
    for w, lst in by_word.items():
        e = kb.data["words"][w]
        if not e["active"]:
            continue
        raw = np.stack([x[0] for x in lst])
        if f"m|{w}" not in kb.arrays or not any(kb.centroid(w, k) is not None for k in kb.senses(w)):
            for (rv, feats, text) in lst:
                memory.add(w, rv, feats, text, p["memory_cap_per_word"], rng)
            refit.add(w)
            continue
        keys, best, top1, top2, X = assign(kb, w, raw)
        thr = e.get("novel_threshold", -1.0)
        new_members = defaultdict(list)
        n_novel = n_contra = 0
        for i, (rv, feats, text) in enumerate(lst):
            vs = keys[best[i]]
            rs, ri = predict(e["rules"], e["default"], feats)
            novel = top1[i] < thr
            if kb.check_on("rule_agreement"):
                if ri is not None:
                    rule = e["rules"][ri]
                    if rs == vs:
                        rule["alpha"] += 1
                        stats["agree"] += 1
                    else:
                        rule["beta"] += 1
                        stats["contradict"] += 1
                        n_contra += 1
                s = e["senses"][vs]
                if ri is not None:
                    s["alpha" if rs == vs else "beta"] += 1
                else:
                    s["alpha" if top1[i] - top2[i] >= p["clear_margin"] else "beta"] += 1
            if novel:
                n_novel += 1
                stats["novel"] += 1
            idx = memory.add(w, rv, feats, text, p["memory_cap_per_word"], rng)
            if idx is not None:
                memory.items[w]["labels"][idx] = vs
            if not novel:
                new_members[vs].append(i)
        # centroids move toward the new evidence (the vectors are not frozen either)
        for k, mem in new_members.items():
            s = e["senses"][k]
            anchor = p["seed_anchor_weight"] if s["origin"] == "seed" else 0.0
            eta = p["centroid_rate"] * len(mem) / (len(mem) + max(s["support"], 1) + anchor)
            c = kb.centroid(w, k)
            kb.set_centroid(w, k, unit((1 - eta) * c + eta * unit(X[mem].mean(0))))
            s["support"] += len(mem)
        for r in e["rules"]:
            kb.update_confidence(r)
        for s in e["senses"].values():
            kb.update_confidence(s)
        e["n_seen"] = e.get("n_seen", 0) + len(lst)
        e["novel_pending"] = e.get("novel_pending", 0) + n_novel
        if kb.check_on("novelty") and e["novel_pending"] >= p["novel_min_points"]:
            refit.add(w)
        if n_contra >= max(5, 0.3 * len(lst)):
            refit.add(w)
        # rules whose confidence fell: revise
        if kb.check_on("revise_rules"):
            weak = [r for r in e["rules"] if r["alpha"] + r["beta"] >= p["rule_min_evidence"]
                    and r["confidence"] < p["rule_revise_below"]]
            if weak:
                old = [(r["conds"], r["sense"], r["confidence"]) for r in weak]
                learn_word_rules(kb, memory, w, actor="self-correction")
                for conds, sense, conf in old:
                    kept = any(r["conds"] == conds and r["sense"] == sense for r in e["rules"])
                    kb.edit("revise_rule" if kept else "delete_rule", f"{w}: IF {' & '.join(conds)} THEN {sense}",
                            f"confidence fell to {conf:.2f} after contradictions on new text"
                            + ("; re-learned from all evidence and kept" if kept else "; replaced"),
                            actor="self-correction")
                stats["rules_revised"] += len(weak)

    # ---- re-fit words that showed novelty or many contradictions ------------------
    refit = sorted(w for w in refit if kb.data["words"][w]["active"])
    if refit:
        new = fit_words(kb, memory, seed_raw, refit, actor="self-correction")
        finalize(kb, memory, refit, new, actor="self-correction")
        novel_thresholds(kb, memory, refit)
        for w in refit:
            kb.data["words"][w]["novel_pending"] = 0
        stats["refit_words"] = len(refit)
        stats["new_senses"] = len(new)
        log(f"re-fitted {len(refit)} words, {len(new)} new meanings")

    # ---- global checks, each validated against the held-out score ------------------
    for name, fn in (("label_consistency", check_labels), ("lexicon_audit", audit_lexicon),
                     ("structure_audit", audit_structures)):
        if not kb.check_on(name):
            continue
        n_before = len(kb.log)
        if objective_fn is None:
            fn(kb, memory, batch)
            continue
        snap = kb.copy()
        sc_before = objective_fn(kb)
        changed = fn(kb, memory, batch)
        if not changed:
            continue
        sc_after = objective_fn(kb)
        common = set(sc_before) & set(sc_after)
        before = objective(kb, None, scores={w: sc_before[w] for w in common})
        after = objective(kb, None, scores={w: sc_after[w] for w in common})
        check = next(c for c in kb.data["checks"] if c["name"] == name)
        if after < before:
            # undo: restore the knowledge, keep the log entries plus a note
            edits = kb.log[n_before:]
            kb.data, kb.arrays = snap.data, snap.arrays
            kb.log = kb.log[:n_before]
            check = next(c for c in kb.data["checks"] if c["name"] == name)
            check["trust"] = check.get("trust", 0) - 1
            kb.edit("undo_check", name, f"its {len(edits)} edits lowered the held-out score "
                    f"{before:.4f} -> {after:.4f}, so they were undone", actor="self-check",
                    undone=[f"{x['kind']} {x['target']}" for x in edits][:20])
            if check["trust"] <= kb.policy.get("check_disable_trust", -3):
                check["enabled"] = False
                kb.edit("disable_check", name, "its edits kept making the AI worse on held-out text",
                        actor="self-check")
        else:
            check["trust"] = check.get("trust", 0) + 1
            kb.edit("keep_check", name, f"held-out score {before:.4f} -> {after:.4f}", actor="self-check",
                    n_edits=len(kb.log) - n_before)

    kb.data["history"].append({"round": rnd, "sentences": len(batch), "uses": n_occ,
                               "seconds": round(time.time() - t0), **dict(stats)})
    log(f"round {rnd}: {dict(stats)} ({time.time() - t0:.0f}s)")
    return stats


# ---------------------------------------------------------------- checks -------
def check_labels(kb, memory, batch=None):
    """Relabel meanings that behave like a different label across words."""
    p = kb.policy
    acc = defaultdict(lambda: defaultdict(float))
    tot = defaultdict(float)
    contrib = {}
    for w in kb.words():
        profs, _ = sense_profiles(kb, memory, w)
        for k, (prof, n) in profs.items():
            lab = kb.data["words"][w]["senses"][k]["label"]
            if lab in ("New",):
                continue
            wgt = float(np.sqrt(n))
            contrib[(w, k)] = (prof, wgt, lab, n)
            for f, v in prof.items():
                acc[lab][f] += wgt * v
            tot[lab] += wgt
    members = defaultdict(set)
    for (w, k), (_, _, lab, _) in contrib.items():
        members[lab].add(w)
    changes = []
    for (w, k), (prof, wgt, lab, n) in contrib.items():
        if n < p["relabel_min_support"] or lab == "ContentUse":
            continue
        # cross-word profiles are a weak signal: by default only labels the AI
        # borrowed for meanings it discovered itself are revisited
        if kb.data["words"][w]["senses"][k]["origin"] == "seed" and not p["relabel_base"]:
            continue
        # only judge a label that several other words also use
        if len(members[lab] - {w}) < 2:
            continue
        own_tot = tot[lab] - wgt
        if own_tot <= 1e-6:
            continue
        own = {f: (acc[lab][f] - wgt * prof.get(f, 0)) / own_tot for f in acc[lab]}
        s_own = cos_dict(prof, own)
        best, s_best = None, -1
        for other in acc:
            if other in (lab, "ContentUse") or len(members[other] - {w}) < 2:
                continue
            s = cos_dict(prof, {f: v / tot[other] for f, v in acc[other].items()})
            if s > s_best:
                best, s_best = other, s
        if best and s_best - s_own >= p["relabel_margin"] and s_best >= p["relabel_min_similarity"]:
            changes.append((s_best - s_own, w, k, lab, best, s_own, s_best))
    changes.sort(reverse=True)
    for _, w, k, lab, best, s_own, s_best in changes[:p.get("max_relabels_per_round", 5)]:
        s = kb.data["words"][w]["senses"][k]
        s["history"].append({"round": kb.data["round"], "label": lab})
        s["label"] = best
        kb.edit("relabel", f"{w}:{k}", f"its uses behave like '{best}' does for other words "
                f"(similarity {s_best:.2f}) more than like '{lab}' (similarity {s_own:.2f})",
                actor="self-correction", old=lab, new=best)
    return bool(changes)


def audit_lexicon(kb, memory, batch):
    """Drop words that hardly act as function words; add words that clearly do."""
    p = kb.policy
    changed = False
    for w, e in kb.words().items():
        it = memory.items.get(w)
        if not it or len(it["labels"]) < p["lexicon_min_uses"]:
            continue
        # a use counts as content only if the vectors (ContentUse meaning) AND the
        # POS tagger (noun/verb/adjective) both say so
        content = 0
        for f, l in zip(it["feats"], it["labels"]):
            tag = next((x[5:] for x in f if x.startswith("self=")), "")
            if l is not None and e["senses"].get(l, {}).get("label") == "ContentUse" and tag in CONTENT_TAGS:
                content += 1
        ratio = 1 - content / len(it["labels"])
        e["function_ratio"] = round(ratio, 3)
        if ratio < p["lexicon_function_ratio_min"]:
            e["active"] = False
            kb.edit("remove_word", w, f"{1 - ratio:.0%} of its {len(it['labels'])} remembered uses are content "
                    "uses by both its vectors and the POS tagger", actor="self-correction")
            changed = True
    # candidates: frequent closed-class words that are not in the lexicon
    forms = set(kb.form_map())
    cand = kb.data.setdefault("candidates", {})
    for r in batch or []:
        toks = tokenize(r["text"])
        for (tok, _, _), tag in zip(toks, pos_tags(toks)):
            low = tok.lower()
            if low in forms or not low.isalpha():
                continue
            c = cand.setdefault(low, [0, 0])
            c[1] += 1
            if tag in CLOSED_TAGS:
                c[0] += 1
    for low, (closed, total) in sorted(cand.items()):
        if closed >= p["lexicon_add_min_count"] and closed / total >= p["lexicon_add_closed_ratio"] \
                and low not in kb.data["words"]:
            tag_cat = _dominant_category(low, batch)
            kb.data["words"][low] = {
                "forms": [low], "categories": [tag_cat], "group": "discovered", "active": True,
                "origin": "discovered", "freq": total, "senses": {
                    "general": {"key": "general", "label": "New", "name": f"{tag_cat} use (discovered)",
                                "category": tag_cat, "gloss": "a function word the AI found by itself",
                                "seed_examples": [], "origin": "discovered", "active": True, "support": 0,
                                "alpha": 0.0, "beta": 0.0, "confidence": 0.0, "cohesion": 0.0, "examples": [],
                                "created_round": kb.data["round"], "history": []}},
                "rules": [], "default": "general", "pos_counts": {}, "structure_fit": {}, "n_seen": 0,
            }
            kb.set_centroid(low, "general", np.zeros(768, np.float32))
            kb.edit("add_word", low, f"seen {total} times, {closed / total:.0%} of them tagged as a "
                    f"closed-class ({tag_cat}) word", actor="self-correction")
            changed = True
    return changed


def _dominant_category(word, batch):
    tags = Counter()
    for r in batch or []:
        if word not in r["text"].lower():
            continue
        toks = tokenize(r["text"])
        for (tok, _, _), tag in zip(toks, pos_tags(toks)):
            if tok.lower() == word and tag in CLOSED_TAGS:
                tags[tag] += 1
    tag = tags.most_common(1)[0][0] if tags else "IN"
    return CLOSED_TAGS.get(tag, "preposition")


def audit_structures(kb, memory, batch=None):
    """Compare each word's categories with the structures its uses actually form."""
    st = kb.data["structures"]
    changed = False
    for w, e in kb.words().items():
        it = memory.items.get(w)
        if not it or len(it["labels"]) < 40:
            continue
        n = len(it["labels"])
        fit = {}
        for cat in set(s["category"] for s in kb.senses(w).values()):
            if cat not in st or cat == "content_use":
                continue
            mem = [f for f, l in zip(it["feats"], it["labels"])
                   if l in e["senses"] and e["senses"][l]["category"] == cat]
            if not mem:
                continue
            ok = sum(1 for f in mem if any(x[6:] in st[cat]["right"] for x in f if x.startswith("R1pos="))
                     or ("last" in f and "PUNCT" in st[cat]["right"]))
            fit[cat] = round(ok / len(mem), 3)
        e["structure_fit"] = fit
        tags = Counter(next((x[5:] for x in f if x.startswith("self=")), "") for f in it["feats"])
        exp = expected_tags(kb, w)
        for tag, cat in TAG_CATEGORY.items():
            if tags[tag] / n >= 0.2 and tag not in exp and cat not in e["categories"] and cat in st:
                e["categories"].append(cat)
                kb.edit("add_category", f"{w}:{cat}", f"{tags[tag] / n:.0%} of its uses are tagged {tag}, "
                        f"the structure of a {cat}", actor="self-correction")
                changed = True
    return changed
