"""Rules: for each word, a short ordered list of 'IF context THEN meaning'.

Learned as a decision list (Rivest 1987; the ordered CN2 style of Clark &
Niblett 1989) from occurrences whose meaning the vectors decided. Each rule
carries evidence counts (alpha agree / beta contradict) and a confidence.
"""
from collections import Counter, defaultdict

import numpy as np

from .features import describe

# Lexical features are allowed but must earn their place with more support.
LEXICAL = ("L1=", "R1=", "objw=", "govw=")


def _support_needed(feat, base):
    return base * 2 if feat.startswith(LEXICAL) else base


def learn_rules(word, feats, labels, policy, allowed=None):
    """feats: list[set[str]], labels: list[str]. Returns (rules, default)."""
    n = len(labels)
    if n == 0:
        return [], None
    counts = Counter(labels)
    default = counts.most_common(1)[0][0]
    if len(counts) == 1:
        return [], default
    min_sup, min_prec = policy["rule_min_support"], policy["rule_min_precision"]
    senses = sorted(counts)
    K = len(senses)
    y = np.array([senses.index(l) for l in labels])

    # candidate conditions: single features, plus pairs of the strongest ones
    fcount = Counter(f for fs in feats for f in fs)
    singles = [f for f, c in fcount.items() if c >= _support_needed(f, min_sup)]
    col = {f: np.array([f in fs for fs in feats]) for f in singles}
    purity = []
    for f in singles:
        purity.append((np.bincount(y[col[f]], minlength=K).max() / col[f].sum(), f))
    purity.sort(reverse=True)
    top = [f for _, f in purity[:25]]
    conds = [((f,), col[f]) for f in singles]
    for x, a in enumerate(top):
        for b in top[x + 1:]:
            if a.split("=")[0] != b.split("=")[0]:
                m = col[a] & col[b]
                if m.sum() >= min_sup:
                    conds.append(((a, b), m))

    remaining = np.ones(n, dtype=bool)
    rules = []
    while len(rules) < policy["rule_max_per_word"] and remaining.any():
        best = None
        for cond, mask in conds:
            cov = mask & remaining
            nc = int(cov.sum())
            if nc < _support_needed(cond[0], min_sup):
                continue
            bc = np.bincount(y[cov], minlength=K)
            s = int(bc.argmax())
            c = int(bc[s])
            if allowed is not None and senses[s] not in allowed:
                continue
            prec = c / nc
            if prec < min_prec:
                continue
            # ties are broken by how telling the condition is on ALL uses,
            # so rules stay readable and general rather than leftovers-only
            glob = np.bincount(y[mask], minlength=K)[s] / mask.sum()
            key = ((c + 1) / (nc + K), round(glob, 3), c, -len(cond))
            if best is None or key > best[0]:
                best = (key, cond, s, cov, c, prec)
        if best is None:
            break
        _, cond, s, cov, c, prec = best
        nc = int(cov.sum())
        rules.append({
            "conds": list(cond), "sense": senses[s], "support": nc, "precision": round(prec, 3),
            "alpha": float(c), "beta": float(nc - c), "confidence": 0.0,
        })
        remaining &= ~cov
        conds = [x for x in conds if x[0] != cond]
    if remaining.any():
        default = senses[int(np.bincount(y[remaining], minlength=K).argmax())]
    return rules, default


def predict(rules, default, feats):
    """Returns (sense, rule_index or None)."""
    for k, r in enumerate(rules):
        if all(c in feats for c in r["conds"]):
            return r["sense"], k
    return default, None


def rule_text(word, rule, sense_name):
    cond = " and ".join(describe(c) for c in rule["conds"])
    return f"'{word}' means {sense_name.upper()} when it is {cond}"


def distinguishability(feats, labels_a_mask, general_only=True, z_min=3.0):
    """Best balanced accuracy of any single feature at telling group A from B.

    Only features whose difference between the groups is statistically clear
    count (two-proportion z-test, z >= z_min), so small groups cannot look
    distinct by chance. With general_only, word-specific features (the exact
    neighbouring word) are not allowed: a meaning must be marked by something
    general (a part of speech, a semantic class, a position), not a topic word."""
    a = np.asarray(labels_a_mask, dtype=bool)
    na, nb = int(a.sum()), int((~a).sum())
    if na == 0 or nb == 0:
        return 0.0, None
    inA, inB = defaultdict(int), defaultdict(int)
    for fs, isA in zip(feats, a):
        for f in fs:
            if general_only and f.startswith(LEXICAL):
                continue
            (inA if isA else inB)[f] += 1
    best, bestf = 0.5, None
    for f in set(inA) | set(inB):
        pa, pb = inA[f] / na, inB[f] / nb
        pool = (inA[f] + inB[f]) / (na + nb)
        se = np.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
        if se == 0 or abs(pa - pb) / se < z_min:
            continue
        bacc = 0.5 * (1 + abs(pa - pb))
        if bacc > best:
            best, bestf = bacc, f
    return best, bestf


def distinctive_features(feats_in, feats_all, k=3, min_share=0.25):
    """Features most over-represented in a group relative to the whole word."""
    n_in, n_all = max(len(feats_in), 1), max(len(feats_all), 1)
    cin = Counter(f for fs in feats_in for f in fs)
    call = Counter(f for fs in feats_all for f in fs)
    scored = []
    for f, c in cin.items():
        share = c / n_in
        if share < min_share:
            continue
        lift = share / (call[f] / n_all)
        scored.append((lift * share, f))
    scored.sort(reverse=True)
    return [f for _, f in scored[:k]]
