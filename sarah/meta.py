"""Step 6: nothing is frozen - the AI edits its own machinery.

The AI judges itself on held-out sentences it never learns from (the probe):
  agreement  - its readable rules and its vectors pick the same meaning
  separation - each unseen use sits clearly inside one meaning
  writing    - told only the meaning, it writes the right function word back
The text is the anchor: an edit to the AI's own settings is kept only when it
makes the AI fit unseen real text better. That is what keeps an AI with no
frozen parts from drifting.

What it can change here: every number in its policy (how it splits, merges,
trusts rules, ...), which BERT layers it listens to and how much, a learned
adapter on top of the vectors (its own weights), how it centres the base
meanings, and which of its self-checks are switched on.
"""
import pickle
import random
import time
from collections import defaultdict

import numpy as np

from .encoder import STORED_LAYERS
from .learn import (encode_occurrences, find_occurrences, finalize, fit_words, log, represent)
from .paths import CACHE
from .rules import predict
from .senses import unit
from .text import SpanFinder

TUNABLE = {
    # name: (low, high, kind)
    "split_silhouette": (0.0, 0.3, "float"), "split_stability": (0.2, 0.95, "float"),
    "split_feature_acc": (0.55, 0.95, "float"), "merge_similarity": (0.5, 0.98, "float"),
    "seed_anchor_weight": (0.0, 300.0, "float"), "rule_min_precision": (0.5, 0.95, "float"),
    "rule_min_support": (2, 40, "int"), "sense_min_support": (2, 40, "int"),
    "split_min_size": (5, 60, "int"), "writer_sense_weight": (0.0, 5.0, "float"),
    "distinct_silhouette": (-0.05, 0.2, "float"), "distinct_feature_acc": (0.5, 0.9, "float"),
    "distinct_min_size": (3, 40, "int"), "feature_z": (1.5, 6.0, "float"),
}


# ------------------------------------------------------------- the probe ------
def build_probe(kb, enc, rows, cap=30, part="probe"):
    """Held-out uses (+ BERT fill-in candidates) used for self-judgement.

    The heldout pool is split in two halves: 'probe' (the AI may look at its
    score here) and 'test' (only for the final report)."""
    path = CACHE / f"{part}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    held = [r for r in rows if r["pool"] == "heldout"]
    held = held[: len(held) // 2] if part == "probe" else held[len(held) // 2:]
    finder = SpanFinder(kb.form_map())
    found = find_occurrences(held, finder, defaultdict(int), cap)
    probe = defaultdict(lambda: {"raw": [], "feats": [], "text": []})
    for w, raw, feats, text in encode_occurrences(enc, found, verbose=False):
        probe[w]["raw"].append(raw)
        probe[w]["feats"].append(feats)
        probe[w]["text"].append(text)
    probe = {w: {"raw": np.stack(v["raw"]), "feats": v["feats"], "text": v["text"]} for w, v in probe.items()}
    add_fill_candidates(kb, enc, probe)
    with open(path, "wb") as f:
        pickle.dump(probe, f, protocol=pickle.HIGHEST_PROTOCOL)
    return probe


def single_token_forms(kb, enc):
    out = {}
    for w, e in kb.data["words"].items():
        for f in e["forms"]:
            ids = enc.token_ids(f)
            if len(ids) == 1 and not f.startswith("'") and f != "n't":
                out.setdefault(ids[0], w)
    return out


def add_fill_candidates(kb, enc, probe, top=10):
    """For each held-out use of a one-token word: BERT's best function words for the slot."""
    vocab = single_token_forms(kb, enc)
    ids = np.array(sorted(vocab))
    texts, where = [], []
    for w, d in probe.items():
        d["cands"] = [None] * len(d["text"])
        for i, t in enumerate(d["text"]):
            a, b = t.index("["), t.index("]")
            if len(enc.token_ids(t[a + 1:b])) != 1:
                continue
            texts.append(t[:a] + "[MASK]" + t[b + 1:])
            where.append((w, i))
    scores = enc.mask_scores(texts, subset=ids)
    for (w, i), sc in zip(where, scores):
        if not sc:
            continue
        lp = sc[0]
        best = np.argsort(-lp)[:top]
        probe[w]["cands"][i] = [(vocab[int(ids[j])], float(lp[j])) for j in best]


# ------------------------------------------------------------- the judge ------
def label_given(kb, cand, label, feats):
    """How much the AI believes word `cand` expresses `label` in this context."""
    e = kb.data["words"].get(cand)
    if not e or not e["active"]:
        return 0.01
    senses = {k: s for k, s in e["senses"].items() if s["active"]}
    tot = sum(max(s["support"], 1) for s in senses.values()) or 1
    prior = sum(max(s["support"], 1) for s in senses.values() if s["label"] == label) / tot
    rs, ri = predict(e["rules"], e["default"], feats)
    if ri is not None:
        conf = e["rules"][ri]["confidence"]
        if senses.get(rs, {}).get("label") == label:
            prior = max(prior, conf)
        else:
            prior = prior * (1 - conf)
    return max(prior, 0.01)


def word_scores(kb, probe, words=None):
    """Per-word (agreement, separation, writing) on held-out text."""
    beta = kb.policy["writer_sense_weight"]
    out = {}
    for w, d in probe.items():
        if words is not None and w not in words:
            continue
        e = kb.data["words"].get(w)
        if not e or not e["active"] or f"m|{w}" not in kb.arrays:
            continue
        keys = [k for k in e["senses"] if e["senses"][k]["active"] and kb.centroid(w, k) is not None]
        if not keys:
            continue
        X = unit(represent(kb, d["raw"]) - kb.arrays[f"m|{w}"])
        C = np.stack([kb.centroid(w, k) for k in keys])
        if C.shape[1] != X.shape[1]:
            continue
        S = X @ C.T
        best = S.argmax(1)
        if len(keys) > 1:
            srt = np.sort(S, 1)
            sep = float((srt[:, -1] - srt[:, -2]).mean())
        else:
            sep = 0.0
        agree, wr, nwr = 0, 0, 0
        for i, feats in enumerate(d["feats"]):
            vs = keys[best[i]]
            rs, _ = predict(e["rules"], e["default"], feats)
            agree += rs == vs
            cands = d["cands"][i] if "cands" in d else None
            if cands:
                label = e["senses"][vs]["label"]
                ctx = {f for f in feats if not f.startswith("self=")}
                scored = [(lp + beta * np.log(label_given(kb, c, label, feats if c == w else ctx)), c)
                          for c, lp in cands]
                wr += max(scored)[1] == w
                nwr += 1
        out[w] = {"agreement": agree / len(d["feats"]), "separation": sep,
                  "writing": wr / nwr if nwr else None, "n": len(d["feats"])}
    return out


def objective(kb, probe, words=None, scores=None):
    sc = scores if scores is not None else word_scores(kb, probe, words)
    if not sc:
        return 0.0
    o = kb.data["objective"]
    ag = np.mean([s["agreement"] for s in sc.values()])
    se = np.mean([s["separation"] for s in sc.values()])
    wv = [s["writing"] for s in sc.values() if s["writing"] is not None]
    wr = np.mean(wv) if wv else 0.0
    tot = o["w_agreement"] + o["w_separation"] + o["w_writing"]
    return float((o["w_agreement"] * ag + o["w_separation"] * se + o["w_writing"] * wr) / tot)


def objective_common(kb_a, kb_b, probe):
    """Score two states on the words both of them still have."""
    a, b = word_scores(kb_a, probe), word_scores(kb_b, probe)
    common = set(a) & set(b)
    return objective(kb_a, probe, scores={w: a[w] for w in common}), \
        objective(kb_b, probe, scores={w: b[w] for w in common})


# ------------------------------------------------------------- proposals ------
def propose(kb, rng):
    """A candidate edit to the AI's own machinery: (description, path, value)."""
    kind = rng.choice(["policy"] * 5 + ["layers"] * 2 + ["centering", "adapter"])
    if kind == "policy":
        name = rng.choice(sorted(TUNABLE))
        lo, hi, typ = TUNABLE[name]
        old = kb.policy[name]
        new = old * rng.choice([0.7, 0.85, 1.2, 1.4]) if old else (lo + hi) / 4
        new = min(hi, max(lo, new))
        new = int(round(new)) if typ == "int" else round(new, 3)
        if new == old:
            return None
        return f"policy.{name}: {old} -> {new}", f"policy.{name}", new
    if kind == "layers":
        w = list(kb.data["encoder"]["layer_weights"])
        i = rng.randrange(len(w))
        w[i] = max(0, w[i] + rng.choice([-1, 1]))
        if sum(w) == 0 or w == kb.data["encoder"]["layer_weights"]:
            return None
        return f"encoder.layer_weights (layers {list(STORED_LAYERS)}): " \
               f"{kb.data['encoder']['layer_weights']} -> {w}", "encoder.layer_weights", w
    if kind == "centering":
        new = "own" if kb.policy["seed_centering"] == "corpus" else "corpus"
        return f"policy.seed_centering -> {new}", "policy.seed_centering", new
    if kind == "adapter":
        if kb.data["encoder"].get("adapter"):
            return "encoder.adapter off", "encoder.adapter", None
        return "encoder.adapter: learn a projection from its own meanings (LDA)", "encoder.adapter", "lda"
    return None


def learn_adapter(kb, memory, dim=256):
    """Fisher LDA (pooled over words) from the AI's current meanings."""
    H = 768
    Sw, Sb = np.zeros((H, H)), np.zeros((H, H))
    saved = kb.data["encoder"].get("adapter")
    kb.data["encoder"]["adapter"] = None
    for w, e in kb.words().items():
        it = memory.items.get(w)
        if not it or len(it["raw"]) < 20:
            continue
        V = represent(kb, memory.raw(w))
        V = V - V.mean(0)
        labs = np.array([l if l is not None else "" for l in it["labels"]])
        for k in set(labs):
            if not k:
                continue
            Vk = V[labs == k]
            if len(Vk) < 3:
                continue
            mu = Vk.mean(0)
            D = Vk - mu
            Sw += D.T @ D
            Sb += len(Vk) * np.outer(mu, mu)
    kb.data["encoder"]["adapter"] = saved
    reg = 0.1 * np.trace(Sw) / H
    from scipy.linalg import eigh
    vals, vecs = eigh(Sb, Sw + reg * np.eye(H))
    W = vecs[:, np.argsort(-vals)[:dim]]
    W = W / np.linalg.norm(W, axis=0, keepdims=True)
    return W.astype(np.float32)


def apply_edit(kb, memory, path, value, reason, actor="self-edit"):
    if path == "encoder.adapter":
        if value == "lda":
            kb.arrays["adapter"] = learn_adapter(kb, memory)
            kb.set("encoder.adapter", "lda", reason, actor)
        else:
            kb.arrays.pop("adapter", None)
            kb.set("encoder.adapter", None, reason, actor)
    else:
        kb.set(path, value, reason, actor)


def meta_step(kb, memory, seed_raw, probe, rng=None, n_words=45):
    """Try a few edits to its own machinery; keep the best one that helps."""
    t0 = time.time()
    rng = rng or random.Random(kb.data["round"] * 7919)
    eligible = [w for w, d in probe.items() if w in kb.words() and len(d["feats"]) >= 8
                and len(kb.senses(w)) >= 2]
    words = rng.sample(eligible, min(n_words, len(eligible)))
    base = objective(kb, probe, set(words))
    tried = []
    for _ in range(kb.policy["meta_candidates"] * 3):
        if len(tried) >= kb.policy["meta_candidates"]:
            break
        prop = propose(kb, rng)
        if prop is None or any(p[0] == prop[0] for p in tried):
            continue
        desc, path, value = prop
        trial = kb.copy()
        saved = {w: list(memory.items[w]["labels"]) for w in words if w in memory.items}
        try:
            apply_edit(trial, memory, path, value, "trial", actor="trial")
            new = fit_words(trial, memory, seed_raw, words, actor="trial")
            finalize(trial, memory, words, new, actor="trial")
            score = objective(trial, probe, set(words))
        finally:
            for w, labs in saved.items():
                memory.items[w]["labels"] = labs
        tried.append((desc, path, value, score))
    tried.sort(key=lambda x: -x[3])
    report = [{"edit": d, "score": round(s, 4)} for d, _, _, s in tried]
    if tried and tried[0][3] >= base + kb.policy["meta_min_gain"]:
        desc, path, value, score = tried[0]
        apply_edit(kb, memory, path, value,
                   f"held-out self-score on {len(words)} words rose {base:.4f} -> {score:.4f} "
                   f"(tried {len(tried)} edits)", actor="self-edit")
        all_words = sorted(kb.words())
        new = fit_words(kb, memory, seed_raw, all_words, actor="self-edit")
        finalize(kb, memory, all_words, new, actor="self-edit")
        from .selfcorrect import novel_thresholds
        novel_thresholds(kb, memory, all_words)
        log(f"self-edit kept: {desc} ({base:.4f} -> {score:.4f}) [{time.time() - t0:.0f}s]")
        kept = desc
    else:
        kb.edit("self_edit_rejected", "machinery", f"no edit beat the current score {base:.4f}",
                actor="self-edit", tried=report)
        log(f"self-edit: nothing beat {base:.4f}; tried {report} [{time.time() - t0:.0f}s]")
        kept = None
    # a switched-off check gets another chance after a while (exploration)
    for c in kb.data["checks"]:
        if not c["enabled"]:
            c["off_rounds"] = c.get("off_rounds", 0) + 1
            if c["off_rounds"] >= 3:
                c["enabled"], c["trust"], c["off_rounds"] = True, -1, 0
                kb.edit("enable_check", c["name"], "re-enabled for another trial after 3 rounds off",
                        actor="self-edit")
    return {"base": base, "tried": report, "kept": kept}
