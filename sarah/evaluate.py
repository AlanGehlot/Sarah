"""Honest measurement.

1. STREUSLE (Schneider et al. 2018): human gold meanings (SNACS supersenses)
   for ~5k preposition/possessive uses. The AI never trains on it.
   * meaning accuracy: does the AI's chosen meaning carry the gold label?
   * grouping quality (B-cubed F1) against the baselines discussed in the
     research: one-cluster-per-word (which a 2025 study found hard to beat),
     plain k-means (no base, no rules), the base meanings alone (no reading).
   * supervised ceiling: BERT vectors + kNN on the gold labels, i.e. the 2026
     preposition-sense approach, cross-validated.
   * writing: told the gold meaning, can it write the original preposition?
2. Held-out test sentences (never read, never used for self-judgement):
   agreement / separation / writing, plus restoring removed function words.
"""
import difflib
import pickle
import random
import zlib
from collections import Counter, defaultdict

import numpy as np

from .learn import represent, seed_protos
from .meta import add_fill_candidates, label_given, objective, single_token_forms, word_scores
from .paths import CACHE, CORPORA
from .senses import unit
from .text import SpanFinder, tokenize


# ------------------------------------------------------------- STREUSLE ------
def load_streusle():
    sents, toks, text_parts = [], [], []
    path = CORPORA / "streusle" / "streusle.conllu"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        if not line.strip():
            if toks:
                sents.append(toks)
            toks = []
            continue
        cols = line.split("\t")
        if "-" in cols[0] or "." in cols[0]:
            continue
        gold = None
        for kv in cols[9].split("|"):
            k, _, v = kv.partition("=")
            if k in ("Supersense", "Supersense[scene]") and v.startswith("p."):
                gold = v[2:]
        toks.append((cols[1], gold, "SpaceAfter=No" not in cols[9]))
    if toks:
        sents.append(toks)
    items = []
    for sid, toks in enumerate(sents):
        text, starts = "", []
        for form, gold, space in toks:
            starts.append((len(text), gold))
            text += form + (" " if space else "")
        items.append((sid, text.strip(), starts))
    return items


def streusle_uses(kb, enc):
    path = CACHE / "streusle_uses.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    finder = SpanFinder({f: w for w, e in kb.data["words"].items() for f in e["forms"]})
    texts, spans, meta = [], [], []
    for sid, text, starts in load_streusle():
        golds = {s: g for s, g in starts if g}
        if not golds:
            continue
        toks = tokenize(text)
        sp = []
        for i, j, w in finder.find(toks):
            cs, ce = toks[i][1], toks[j - 1][2]
            g = next((golds[s] for s in golds if cs <= s < ce), None)
            if g:
                sp.append((cs, ce))
                meta.append((len(texts), len(sp) - 1, w, g, text))
        if sp:
            texts.append(text)
            spans.append(sp)
    vecs = enc.encode_spans(texts, spans)
    uses = defaultdict(lambda: {"raw": [], "gold": [], "text": []})
    for ti, k, w, g, text in meta:
        v = vecs[ti][k]
        if np.isnan(v).any():
            continue
        cs, ce = spans[ti][k]
        uses[w]["raw"].append(v)
        uses[w]["gold"].append(g)
        uses[w]["text"].append(text[:cs] + "[" + text[cs:ce] + "]" + text[ce:])
    uses = {w: {"raw": np.stack(d["raw"]), "gold": d["gold"], "text": d["text"]} for w, d in uses.items()}
    with open(path, "wb") as f:
        pickle.dump(uses, f, protocol=pickle.HIGHEST_PROTOCOL)
    return uses


def streusle_half(uses, part):
    """Split by sentence: 'dev' (used while designing Sarah) and 'test' (only reported)."""
    out = {}
    for w, d in uses.items():
        idx = [i for i, t in enumerate(d["text"])
               if (zlib.crc32(t.replace("[", "").replace("]", "").encode()) % 2 == 0) == (part == "dev")]
        if idx:
            out[w] = {"raw": d["raw"][idx], "gold": [d["gold"][i] for i in idx], "text": [d["text"][i] for i in idx]}
    return out


def bcubed(clusters, gold):
    clusters, gold = list(clusters), list(gold)
    n = len(gold)
    P = R = 0.0
    for i in range(n):
        same_c = [j for j in range(n) if clusters[j] == clusters[i]]
        same_g = [j for j in range(n) if gold[j] == gold[i]]
        both = sum(1 for j in same_c if gold[j] == gold[i])
        P += both / len(same_c)
        R += both / len(same_g)
    P, R = P / n, R / n
    return 2 * P * R / (P + R) if P + R else 0.0


def kmeans_baseline(X_train, X_test, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    best, best_s = None, -1
    for k in range(2, 7):
        if len(X_train) < 3 * k:
            break
        km = KMeans(k, n_init=4, random_state=seed).fit(X_train)
        s = silhouette_score(X_train, km.labels_, metric="cosine")
        if s > best_s:
            best, best_s = km, s
    if best is None:
        return np.zeros(len(X_test), dtype=int)
    return best.predict(X_test)


def knn_ceiling(X, gold, k=5, folds=5, seed=0):
    idx = np.arange(len(gold))
    np.random.default_rng(seed).shuffle(idx)
    gold = np.array(gold)
    correct = 0
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        S = X[te] @ X[tr].T
        nn = np.argsort(-S, 1)[:, :k]
        for row, i in enumerate(te):
            correct += Counter(gold[tr][nn[row]]).most_common(1)[0][0] == gold[i]
    return correct / len(gold)


def eval_streusle(kb, enc, memory, seed_raw, min_n=10, part="test"):
    uses = streusle_uses(kb, enc)
    if part in ("dev", "test"):
        uses = streusle_half(uses, part)
    rows, tot = [], Counter()
    for w, d in sorted(uses.items()):
        e = kb.data["words"].get(w)
        n = len(d["gold"])
        if not e or not e["active"] or n < min_n or f"m|{w}" not in kb.arrays:
            continue
        keys = [k for k, s in e["senses"].items() if s["active"] and kb.centroid(w, k) is not None]
        if not keys:
            continue
        m = kb.arrays[f"m|{w}"]
        X = unit(represent(kb, d["raw"]) - m)
        C = np.stack([kb.centroid(w, k) for k in keys])
        ours = [keys[i] for i in (X @ C.T).argmax(1)]
        ours_lab = [e["senses"][k]["label"] for k in ours]
        gold = d["gold"]
        # base meanings only (no reading)
        protos = seed_protos(kb, w, seed_raw, m)
        pk = list(protos)
        if pk:
            P = np.stack([protos[k] for k in pk])
            base = [pk[i] for i in (X @ P.T).argmax(1)]
            base_lab = [e["senses"][k]["label"] for k in base]
        else:
            base, base_lab = ["?"] * n, ["?"] * n
        # most frequent meanings
        mfs_gold = Counter(gold).most_common(1)[0][0]
        top_sense = max(keys, key=lambda k: e["senses"][k]["support"])
        mfs_ours = e["senses"][top_sense]["label"]
        it = memory.items.get(w)
        Xtr = unit(represent(kb, memory.raw(w)) - m) if it and it["raw"] else X
        km = kmeans_baseline(Xtr, X)
        r = {
            "word": w, "n": n, "gold_labels": len(set(gold)), "our_senses": len(set(ours)),
            "acc_ours": np.mean([a == g for a, g in zip(ours_lab, gold)]),
            "acc_base_only": np.mean([a == g for a, g in zip(base_lab, gold)]),
            "acc_mfs_ours": np.mean([mfs_ours == g for g in gold]),
            "acc_mfs_gold": np.mean([mfs_gold == g for g in gold]),
            "acc_knn_supervised": knn_ceiling(X, gold) if n >= 20 else np.nan,
            "b3_ours": bcubed(ours, gold), "b3_one_cluster": bcubed([0] * n, gold),
            "b3_kmeans": bcubed(km, gold), "b3_base_only": bcubed(base, gold),
        }
        rows.append(r)
    if not rows:
        return {"words": [], "summary": {}}
    W = np.array([r["n"] for r in rows], dtype=float)
    summary = {"part": part, "words": len(rows), "uses": int(W.sum())}
    for key in rows[0]:
        if key.startswith(("acc_", "b3_")):
            vals = np.array([r[key] for r in rows], dtype=float)
            ok = ~np.isnan(vals)
            summary[key] = round(float((vals[ok] * W[ok]).sum() / W[ok].sum()), 4)
    summary.update(eval_streusle_writing(kb, enc, uses))
    return {"words": rows, "summary": summary}


def eval_streusle_writing(kb, enc, uses, top=10):
    """Told the gold meaning, write the preposition back (BERT alone vs BERT + meaning map)."""
    vocab = single_token_forms(kb, enc)
    preps = {i: w for i, w in vocab.items()
             if any(c in kb.data["words"][w]["categories"] for c in ("preposition",))}
    ids = np.array(sorted(preps))
    texts, items = [], []
    for w, d in uses.items():
        if w not in preps.values():
            continue
        for t, g in zip(d["text"], d["gold"]):
            a, b = t.index("["), t.index("]")
            texts.append(t[:a] + "[MASK]" + t[b + 1:])
            toks = tokenize(t[:a] + t[a + 1:b] + t[b + 1:])
            items.append((w, g, t, a))
    if not texts:
        return {}
    scores = enc.mask_scores(texts, subset=ids)
    from .features import occurrence_features, pos_tags
    beta = kb.policy["writer_sense_weight"]
    ok_bert = ok_map = 0
    for (w, g, t, a), sc in zip(items, scores):
        lp = sc[0]
        best = np.argsort(-lp)[:top]
        cands = [(preps[int(ids[j])], float(lp[j])) for j in best]
        ok_bert += cands[0][0] == w
        plain = t.replace("[", "").replace("]", "")
        toks = tokenize(plain)
        i = next((k for k, (_, s, _) in enumerate(toks) if s == a), None)
        feats = set()
        if i is not None:
            feats = {f for f in occurrence_features(toks, pos_tags(toks), i, i + 1) if not f.startswith("self=")}
        scored = [(lp_ + beta * np.log(label_given(kb, c, g, feats)), c) for c, lp_ in cands]
        ok_map += max(scored)[1] == w
    n = len(items)
    return {"write_uses": n, "write_bert_only": round(ok_bert / n, 4), "write_with_map": round(ok_map / n, 4)}


# ------------------------------------------------------------- held-out test --
def eval_heldout(kb, enc, rows, n_restore=40):
    from .meta import build_probe
    test = build_probe(kb, enc, rows, part="test")
    sc = word_scores(kb, test)
    beta = kb.policy["writer_sense_weight"]
    kb.policy["writer_sense_weight"] = 0.0
    sc0 = word_scores(kb, test)
    kb.policy["writer_sense_weight"] = beta
    wv = [s["writing"] for s in sc.values() if s["writing"] is not None]
    wv0 = [s["writing"] for s in sc0.values() if s["writing"] is not None]
    out = {
        "words": len(sc), "uses": int(sum(s["n"] for s in sc.values())),
        "agreement": round(float(np.mean([s["agreement"] for s in sc.values()])), 4),
        "separation": round(float(np.mean([s["separation"] for s in sc.values()])), 4),
        "writing_with_map": round(float(np.mean(wv)), 4), "writing_bert_only": round(float(np.mean(wv0)), 4),
        "objective": round(objective(kb, test, scores=sc), 4),
    }
    out.update(eval_restore(kb, enc, rows, n_restore))
    return out


def eval_restore(kb, enc, rows, n=40, seed=0):
    """Remove the function words from unseen sentences; can the AI put them back?"""
    from .writer import Writer
    held = [r for r in rows if r["pool"] == "heldout"]
    held = held[len(held) // 2:]
    rng = random.Random(seed)
    sample = [r for r in rng.sample(held, min(len(held), 400)) if 8 <= len(r["text"].split()) <= 18][:n]
    writer = Writer(kb, enc)
    finder = SpanFinder(kb.form_map())
    single = set(writer.single.values())
    tp = fp = fn = 0
    examples = []
    for r in sample:
        toks = [t for t, _, _ in tokenize(r["text"])]
        fw = set()
        for i, j, w in finder.find(tokenize(r["text"])):
            if j - i == 1 and toks[i].lower() in single:
                fw.add(i)
        orig = [t.lower() for t in toks]
        skeleton = [t for k, t in enumerate(toks) if k not in fw]
        out, _ = writer.insert(" ".join(skeleton), max_insert=len(fw) + 3)
        hyp = [t.lower() for t, _, _ in tokenize(out)]
        sm = difflib.SequenceMatcher(a=orig, b=hyp, autojunk=False)
        matched = sum(b.size for b in sm.get_matching_blocks())
        content = len(skeleton)
        tp_r = max(0, matched - content)
        tp += tp_r
        fp += max(0, len(hyp) - content - tp_r)
        fn += len(fw) - tp_r
        if len(examples) < 6:
            examples.append({"original": r["text"], "skeleton": " ".join(skeleton), "restored": out})
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    return {"restore_sentences": len(sample), "restore_precision": round(P, 4), "restore_recall": round(R, 4),
            "restore_f1": round(2 * P * R / (P + R), 4) if P + R else 0.0, "restore_examples": examples}
