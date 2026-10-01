"""Grouping the uses of one word into meanings.

Start from the base meanings (seed prototypes) as anchors, let the data move
them (anchored k-means), then:
  * split a meaning when it hides two groups that are
      - separated in vector space (silhouette, Rousseeuw 1987),
      - stable under resampling (adjusted Rand index of bootstrap re-fits),
      - and tellable apart by a readable context feature.
    The last test is the answer to the finding that purely unsupervised
    clustering often does no better than one cluster per word: a split is only
    believed when the readable layer can confirm it.
  * merge meanings whose centres coincide.
  * meanings with too little support become inactive (kept, can come back).
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .rules import distinguishability


def unit(X):
    X = np.asarray(X, dtype=np.float32)
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-9)


def _assign(X, C, alive):
    S = X @ C.T
    if alive is not None:
        S[:, ~alive] = -np.inf
    return S.argmax(1)


def anchored_kmeans(X, C, anchors, anchor_w, iters, alive=None):
    C = unit(C)
    for _ in range(iters):
        lab = _assign(X, C, alive)
        newC = C.copy()
        for s in range(len(C)):
            if alive is not None and not alive[s]:
                continue
            m = lab == s
            tot = X[m].sum(0)
            if anchors[s] is not None:
                tot = tot + anchor_w * anchors[s]
            if m.any() or anchors[s] is not None:
                newC[s] = unit(tot)
        done = np.abs(newC - C).max() < 1e-4
        C = newC
        if done:
            break
    return C, _assign(X, C, alive)


def _reduce(X, k=48):
    Xc = X - X.mean(0)
    k = min(k, min(Xc.shape) - 1)
    if k < 2:
        return X
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :k] * S[:k]


def try_split(X, feats, policy, anchor, seed=0):
    n = len(X)
    min_size = policy["split_min_size"]
    if n < 2 * min_size:
        return None
    Z = _reduce(X)
    km = KMeans(2, n_init=4, random_state=seed).fit(Z)
    lab = km.labels_
    part = lab == 1
    if min(part.sum(), (~part).sum()) < min_size:
        return None
    sil = float(silhouette_score(X, lab, metric="cosine", sample_size=min(n, 300), random_state=seed))
    if sil < policy["split_silhouette"]:
        return None
    rng = np.random.default_rng(seed)
    aris = []
    for b in range(4):
        sub = rng.choice(n, int(0.8 * n), replace=False)
        lab2 = KMeans(2, n_init=2, random_state=b + 1).fit(Z[sub]).labels_
        aris.append(adjusted_rand_score(lab[sub], lab2))
    stab = float(np.mean(aris))
    if stab < policy["split_stability"]:
        return None
    acc, feat = distinguishability(feats, part, z_min=policy["feature_z"])
    if acc < policy["split_feature_acc"]:
        return None
    # the half less like the existing meaning becomes the new one
    if anchor is not None:
        if unit(X[part].mean(0)) @ anchor > unit(X[~part].mean(0)) @ anchor:
            part = ~part
    elif part.sum() > (~part).sum():
        part = ~part
    return part, {"silhouette": round(sil, 3), "stability": round(stab, 3),
                  "feature": feat, "feature_acc": round(acc, 3)}


def pair_distinct(X, feats, lab, a, b, policy, seed=0, both_base=False):
    """Are meanings a and b really two?

    Discovered meanings must prove themselves twice: separated in vector space
    and told apart by a readable context feature. Two meanings that both come
    from the base already have evidence (the base examples), so unless
    policy.base_needs_feature is set they only need vector separation and
    enough uses."""
    idx = np.where((lab == a) | (lab == b))[0]
    part = lab[idx] == a
    if min(part.sum(), (~part).sum()) < policy["distinct_min_size"]:
        return False, "too few uses to show they differ"
    sil = float(silhouette_score(X[idx], part.astype(int), metric="cosine",
                                 sample_size=min(len(idx), 300), random_state=seed))
    acc, feat = distinguishability([feats[i] for i in idx], part, z_min=policy["feature_z"])
    if sil < policy["distinct_silhouette"]:
        return False, f"not separated in vector space (silhouette {sil:.3f})"
    if acc < policy["distinct_feature_acc"] and not (both_base and not policy["base_needs_feature"]):
        return False, f"no general context feature tells them apart (best {feat}, {acc:.2f})"
    return True, f"distinct (silhouette {sil:.3f}, {feat} {acc:.2f})"


def fit_word(X, feats, keys, anchors, init, policy, allow_structure_change=True, seed=0):
    """Fit the meanings of one word.

    X: (n, d) unit vectors of its uses; feats: their context features.
    keys: sense keys; anchors: per key a unit prototype from the base, or None;
    init: per key an initial centre (unit) or None.
    Returns dict(keys, C, labels, events).
    """
    keys = list(keys)
    anchors = list(anchors)
    w = policy["seed_anchor_weight"]
    C = np.stack([init[i] if init[i] is not None else anchors[i] for i in range(len(keys))])
    events = []
    if len(X) == 0:
        return {"keys": keys, "C": unit(C), "labels": np.zeros(0, dtype=int), "events": events}
    C, lab = anchored_kmeans(X, C, anchors, w, policy["kmeans_iters"])

    if allow_structure_change and len(X) >= policy["min_word_occurrences"]:
        # --- splits: discover meanings the base did not have --------------------
        n_new, tested = 0, {}
        for _ in range(policy["max_senses_per_word"]):
            if len(keys) >= policy["max_senses_per_word"]:
                break
            sizes = np.bincount(lab, minlength=len(keys))
            done = True
            for s in np.argsort(-sizes):
                if tested.get(s) == sizes[s]:
                    continue
                tested[s] = sizes[s]
                idx = np.where(lab == s)[0]
                res = try_split(X[idx], [feats[i] for i in idx], policy, anchors[s], seed=seed)
                if res is None:
                    continue
                part, info = res
                n_new += 1
                new_key = f"_new{n_new}"
                keys.append(new_key)
                anchors.append(None)
                C = np.vstack([C, unit(X[idx][part].mean(0))[None]])
                old = X[idx][~part].sum(0) + (w * anchors[s] if anchors[s] is not None else 0)
                C[s] = unit(old)
                C, lab = anchored_kmeans(X, C, anchors, w, policy["kmeans_iters"])
                events.append({"kind": "split", "from": keys[s], "new": new_key,
                               "size": int(part.sum()), **info})
                done = False
                break
            if done:
                break
        # --- merges: two meanings that are really one ----------------------------
        # Two meanings stay apart only if they would pass as a split themselves:
        # separated in vector space AND told apart by a general context feature.
        alive = np.ones(len(keys), dtype=bool)
        judged = {}
        while True:
            sizes = np.bincount(lab, minlength=len(keys))
            live = [s for s in range(len(keys)) if alive[s] and sizes[s] > 0]
            best = None
            for x, a in enumerate(live):
                for b in live[x + 1:]:
                    sim = float(C[a] @ C[b])
                    why = None
                    if sim >= policy["merge_similarity"]:
                        why = "centres almost the same"
                    elif sim >= policy["distinct_check_similarity"]:
                        key = (a, b, sizes[a], sizes[b])
                        if key not in judged:
                            judged[key] = pair_distinct(X, feats, lab, a, b, policy, seed,
                                                        both_base=anchors[a] is not None and anchors[b] is not None)
                        ok, info = judged[key]
                        if not ok:
                            why = info
                    if why and (best is None or sim > best[0]):
                        best = (sim, a, b, why)
            if best is None:
                break
            sim, a, b, why = best
            # keep the one with a base anchor, else the bigger one
            keep, drop = a, b
            if (anchors[b] is not None and anchors[a] is None) or (
                    (anchors[a] is None) == (anchors[b] is None) and sizes[b] > sizes[a]):
                keep, drop = b, a
            alive[drop] = False
            events.append({"kind": "merge", "into": keys[keep], "from": keys[drop],
                           "similarity": round(sim, 3), "size": int(sizes[drop]), "why": why})
            C, lab = anchored_kmeans(X, C, anchors, w, policy["kmeans_iters"], alive=alive)
    return {"keys": keys, "C": unit(C), "labels": lab, "events": events}
