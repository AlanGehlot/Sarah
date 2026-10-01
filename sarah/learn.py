"""Steps 1-4: start from the base, read text, group the uses, build meanings + rules."""
import json
import pickle
import random
import time
from collections import Counter, defaultdict

import numpy as np

from .corpus import build_corpus
from .encoder import Encoder, mix
from .features import occurrence_features, pos_tags
from .kb import KB
from .paths import CACHE
from .rules import distinctive_features, learn_rules
from .senses import fit_word, unit
from .text import SpanFinder, tokenize

PROFILE_PREFIX = ("obj=", "gov=", "objpos=", "govpos=", "R1pos=", "L1pos=", "self=", "R2pos=")
PROFILE_FLAGS = {"Rclause", "first", "last", "capitalized"}
CONTENT_TAGS = {"NN", "NNS", "NNP", "NNPS", "VB", "VBD", "VBZ", "VBP", "VBN", "VBG", "JJ", "JJR", "JJS"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- memory -----
class Memory:
    """The uses of each word the AI has read and keeps (reservoir-sampled)."""

    def __init__(self):
        self.items = defaultdict(lambda: {"raw": [], "feats": [], "text": [], "labels": [], "seen": 0})

    def add(self, word, raw, feats, text, cap, rng):
        it = self.items[word]
        it["seen"] += 1
        if len(it["raw"]) < cap:
            it["raw"].append(raw)
            it["feats"].append(feats)
            it["text"].append(text)
            it["labels"].append(None)
            return len(it["raw"]) - 1
        k = rng.randrange(it["seen"])
        if k < cap:
            it["raw"][k], it["feats"][k], it["text"][k], it["labels"][k] = raw, feats, text, None
            return k
        return None

    def raw(self, word):
        it = self.items.get(word)
        if not it or not it["raw"]:
            return np.zeros((0, 0, 0), dtype=np.float16)
        return np.stack(it["raw"])

    def save(self, name="memory"):
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(CACHE / f"{name}.pkl", "wb") as f:
            pickle.dump(dict(self.items), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, name="memory"):
        m = cls()
        with open(CACHE / f"{name}.pkl", "rb") as f:
            m.items.update(pickle.load(f))
        return m


# ------------------------------------------------------------ reading text ----
def find_occurrences(rows, finder, counts=None, cap=None):
    """Find function words; keep at most `cap` per word (counts updated)."""
    out = []
    for r in rows:
        toks = tokenize(r["text"])
        spans = finder.find(toks)
        if counts is not None:
            keep = []
            for i, j, w in spans:
                if counts[w] < cap:
                    counts[w] += 1
                    keep.append((i, j, w))
            spans = keep
        if spans:
            out.append((r, toks, spans))
    return out


def encode_occurrences(enc, found, verbose=True):
    """POS-tag, featurise and encode. Yields (word, raw(L,H), feats, marked_text)."""
    texts, charspans, meta = [], [], []
    for r, toks, spans in found:
        tags = pos_tags(toks)
        texts.append(r["text"])
        cs = []
        for i, j, w in spans:
            cs.append((toks[i][1], toks[j - 1][2]))
            meta.append((len(texts) - 1, len(cs) - 1, w, occurrence_features(toks, tags, i, j)))
        charspans.append(cs)
    t0 = time.time()

    def prog(done, total):
        if verbose and (done % 4800 < 48 or done == total):
            rate = done / max(time.time() - t0, 1e-6)
            log(f"  encoded {done}/{total} sentences ({rate:.0f}/s)")

    vecs = enc.encode_spans(texts, charspans, progress=prog)
    for ti, k, w, feats in meta:
        v = vecs[ti][k]
        if np.isnan(v).any():
            continue
        cs, ce = charspans[ti][k]
        t = texts[ti]
        yield w, v, feats, t[:cs] + "[" + t[cs:ce] + "]" + t[ce:]


def seed_examples(kb):
    """(word, key, text, (cs, ce)) for every base example sentence."""
    out = []
    for w, e in kb.data["words"].items():
        for k, s in e["senses"].items():
            for ex in s.get("seed_examples", []):
                a, b = ex.index("["), ex.index("]")
                text = ex[:a] + ex[a + 1:b] + ex[b + 1:]
                out.append((w, k, text, (a, b - 1)))
    return out


def encode_seeds(enc, kb):
    ex = seed_examples(kb)
    vecs = enc.encode_spans([t for _, _, t, _ in ex], [[sp] for _, _, _, sp in ex])
    seed_raw = defaultdict(list)
    for (w, k, _, _), v in zip(ex, vecs):
        if not np.isnan(v[0]).any():
            seed_raw[(w, k)].append(v[0])
    return {key: np.stack(v) for key, v in seed_raw.items()}


# ------------------------------------------------------------ vector space ----
def represent(kb, raw):
    if raw.size == 0:
        return np.zeros((0, 768), dtype=np.float32)
    v = mix(raw, kb.data["encoder"]["layer_weights"])
    A = kb.arrays.get("adapter")
    if kb.data["encoder"].get("adapter") and A is not None:
        v = v @ A
    return v


def word_space(kb, word, raw, seed_raw):
    """Unit vectors of a word's uses, centred on the word's mean use."""
    V = represent(kb, raw)
    if len(V) >= 3:
        m = V.mean(0)
    else:
        S = [represent(kb, r) for (w, _), r in seed_raw.items() if w == word]
        m = np.concatenate(S).mean(0) if S else np.zeros(V.shape[1] if len(V) else 768, np.float32)
    return unit(V - m) if len(V) else V, m


def seed_protos(kb, word, seed_raw, m):
    keys = [k for k in kb.data["words"][word]["senses"] if (word, k) in seed_raw]
    if not keys:
        return {}
    vs = {k: represent(kb, seed_raw[(word, k)]) for k in keys}
    if kb.policy["seed_centering"] == "own" and len(keys) > 1:
        m = np.concatenate(list(vs.values())).mean(0)
    return {k: unit(unit(v - m).mean(0)) for k, v in vs.items()}


# ------------------------------------------------------------ profiles --------
def gen_profile(feats_list):
    c = Counter(f for fs in feats_list for f in fs if f.startswith(PROFILE_PREFIX) or f in PROFILE_FLAGS)
    n = max(len(feats_list), 1)
    return {f: v / n for f, v in c.items()}


def cos_dict(a, b):
    num = sum(v * b.get(k, 0.0) for k, v in a.items())
    da = np.sqrt(sum(v * v for v in a.values()))
    db = np.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da > 0 and db > 0 else 0.0


def sense_profiles(kb, memory, word):
    it = memory.items.get(word)
    if not it:
        return {}, {}
    wp = gen_profile(it["feats"])
    out = {}
    for k in kb.senses(word):
        fl = [f for f, l in zip(it["feats"], it["labels"]) if l == k]
        if fl:
            p = gen_profile(fl)
            out[k] = ({f: p.get(f, 0) - wp.get(f, 0) for f in set(p) | set(wp)}, len(fl))
    return out, wp


def label_profiles(kb, memory, exclude=None):
    acc = defaultdict(lambda: defaultdict(float))
    tot = defaultdict(float)
    for w in kb.words():
        profs, _ = sense_profiles(kb, memory, w)
        for k, (p, n) in profs.items():
            if exclude and (w, k) == exclude:
                continue
            lab = kb.data["words"][w]["senses"][k]["label"]
            if lab in ("New",):
                continue
            wgt = np.sqrt(n)
            for f, v in p.items():
                acc[lab][f] += wgt * v
            tot[lab] += wgt
    return {lab: {f: v / tot[lab] for f, v in d.items()} for lab, d in acc.items()}


def expected_tags(kb, word):
    st = kb.data["structures"]
    tags = set()
    for c in kb.data["words"][word]["categories"]:
        if c != "content_use" and c in st:
            tags |= set(st[c]["self_tags"])
    return tags


def name_new_sense(kb, memory, word, key, lprofs):
    """Give a discovered meaning a label (borrowed from other words) and a name."""
    it = memory.items[word]
    fl = [f for f, l in zip(it["feats"], it["labels"]) if l == key]
    tags = Counter(f[5:] for fs in fl for f in fs if f.startswith("self="))
    exp = expected_tags(kb, word)
    unexpected = sum(c for t, c in tags.items() if t in CONTENT_TAGS and t not in exp)
    top = distinctive_features(fl, it["feats"], k=2)
    from .features import describe
    where = ", ".join(describe(f) for f in top) or "in varied contexts"
    if fl and unexpected / len(fl) >= 0.6:
        return "ContentUse", f"content use: {where}", 1.0
    # first: is it a variant of one of this word's own base meanings? (vectors)
    c = kb.centroid(word, key)
    best_own, own_sim = None, -1.0
    for k, s in kb.data["words"][word]["senses"].items():
        if k == key or s["origin"] != "seed" or kb.centroid(word, k) is None:
            continue
        sim = float(c @ kb.centroid(word, k))
        if sim > own_sim:
            best_own, own_sim = s, sim
    if best_own is not None and own_sim >= kb.policy["variant_similarity"]:
        return best_own["label"], f"{best_own['name']} - variant: {where}", own_sim
    # otherwise: borrow the label whose behaviour across all words it matches
    profs, _ = sense_profiles(kb, memory, word)
    if key not in profs:
        return "New", f"new use: {where}", 0.0
    p = profs[key][0]
    best, best_sim = "New", 0.0
    for lab, lp in lprofs.items():
        s = cos_dict(p, lp)
        if s > best_sim:
            best, best_sim = lab, s
    if best_sim < kb.policy.get("label_min_similarity", 0.3):
        return "New", f"new use: {where}", best_sim
    return best, f"{best} (discovered): {where}", best_sim


# ------------------------------------------------------------ fitting ---------
def fit_words(kb, memory, seed_raw, words, actor="learner", allow_structure_change=True):
    """Fit meanings of the given words from memory; updates kb + memory labels."""
    p = kb.policy
    new_senses = []
    for word in words:
        e = kb.data["words"][word]
        raw = memory.raw(word)
        X, m = word_space(kb, word, raw, seed_raw)
        kb.arrays[f"m|{word}"] = m
        protos = seed_protos(kb, word, seed_raw, m)
        it = memory.items[word]
        keys, anchors, init = [], [], []
        for k, s in e["senses"].items():
            members = [i for i, l in enumerate(it["labels"]) if l == k] if raw.size else []
            anchor = protos.get(k) if s["origin"] == "seed" else None
            if members:
                tot = X[members].sum(0) + (p["seed_anchor_weight"] * anchor if anchor is not None else 0)
                start = unit(tot)
            elif anchor is not None:
                start = anchor
            else:
                c = kb.centroid(word, k)
                if c is None or c.shape[0] != X.shape[1] or not s["active"]:
                    continue
                start = unit(c)
            keys.append(k)
            anchors.append(anchor)
            init.append(start)
        if not keys:
            continue
        if len(X) == 0:
            for k, c in zip(keys, init):
                kb.set_centroid(word, k, c)
            continue
        res = fit_word(X, it["feats"], keys, anchors, init, p,
                       allow_structure_change=allow_structure_change and kb.check_on("split_merge"))
        rename = {}
        for ev in res["events"]:
            if ev["kind"] == "split":
                parent = rename.get(ev["from"], ev["from"])
                nk = _fresh_key(e, "new")
                rename[ev["new"]] = nk
                e["senses"][nk] = {
                    "key": nk, "label": "New", "name": "new use", "category": e["senses"][parent]["category"]
                    if parent in e["senses"] else e["categories"][0],
                    "gloss": "", "seed_examples": [], "origin": "discovered", "active": True,
                    "support": 0, "alpha": 0.0, "beta": 0.0, "confidence": 0.0, "cohesion": 0.0,
                    "examples": [], "created_round": kb.data["round"], "history": [],
                    "parent": parent,
                }
                new_senses.append((word, nk))
                kb.edit("new_sense", f"{word}:{nk}", f"the uses of '{word}:{parent}' form two groups that a "
                        f"context feature tells apart ({ev['feature']}, accuracy {ev['feature_acc']}); "
                        f"silhouette {ev['silhouette']}, stability {ev['stability']}", actor=actor,
                        size=ev["size"])
            elif ev["kind"] == "merge":
                into, frm = rename.get(ev["into"], ev["into"]), rename.get(ev["from"], ev["from"])
                kb.edit("merge", f"{word}:{frm}->{word}:{into}",
                        f"{ev['why']} (centre similarity {ev['similarity']})", actor=actor, size=ev["size"])
        final_keys = [rename.get(k, k) for k in res["keys"]]
        C = res["C"]
        sizes = np.bincount(res["labels"], minlength=len(final_keys))
        small = len(X) >= p["min_word_occurrences"]
        live = np.array([not small or sizes[i] >= p["sense_min_support"] for i in range(len(final_keys))])
        if not live.any():
            live[int(sizes.argmax())] = True
        S = X @ C.T
        S[:, ~live] = -np.inf
        lab_idx = S.argmax(1)
        labels = [final_keys[i] for i in lab_idx]
        it["labels"] = labels
        sims = (X * C[lab_idx]).sum(1)
        sizes = Counter(labels)
        for idx, k in enumerate(final_keys):
            s = e["senses"][k]
            kb.set_centroid(word, k, C[idx])
            s["support"] = int(sizes.get(k, 0))
            mem = [i for i, l in enumerate(labels) if l == k]
            s["cohesion"] = round(float(sims[mem].mean()), 4) if mem else 0.0
            if mem:
                s["examples"], seen = [], set()
                for i in sorted(mem, key=lambda i: -sims[i]):
                    plain = it["text"][i].replace("[", "").replace("]", "")
                    if plain not in seen:
                        seen.add(plain)
                        s["examples"].append(it["text"][i])
                    if len(s["examples"]) == 3:
                        break
            was = s["active"]
            s["active"] = bool(live[idx])
            if was and not s["active"]:
                kb.edit("deactivate_sense", f"{word}:{k}", f"only {s['support']} of {len(X)} uses fit it",
                        actor=actor)
            elif not was and s["active"]:
                kb.edit("reactivate_sense", f"{word}:{k}", f"{s['support']} uses now fit it", actor=actor)
        # function-word share and POS profile
        tags = Counter(f[5:] for fs in it["feats"] for f in fs if f.startswith("self="))
        e["pos_counts"] = dict(tags.most_common(8))
    return new_senses


def _fresh_key(entry, base):
    i = 1
    while f"{base}{i}" in entry["senses"]:
        i += 1
    return f"{base}{i}"


def finalize(kb, memory, words, new_senses, actor="learner"):
    """Name new meanings, learn rules, compute confidences."""
    lprofs = label_profiles(kb, memory)
    for word, key in new_senses:
        s = kb.data["words"][word]["senses"][key]
        label, name, sim = name_new_sense(kb, memory, word, key, lprofs)
        s["label"], s["name"] = label, name
        s["gloss"] = f"discovered from {s['support']} uses; label borrowed by similarity {sim:.2f}"
        kb.edit("name_sense", f"{word}:{key}", f"named '{name}'", actor=actor, label=label)
        if label == "ContentUse":
            s["category"] = "content_use"
    for word in words:
        learn_word_rules(kb, memory, word, actor)


def learn_word_rules(kb, memory, word, actor="learner"):
    e = kb.data["words"][word]
    it = memory.items.get(word)
    if not it or not it["labels"]:
        e["rules"] = []
        return
    active = set(kb.senses(word))
    pairs = [(f, l) for f, l in zip(it["feats"], it["labels"]) if l in active]
    if not pairs:
        return
    rules, default = learn_rules(word, [f for f, _ in pairs], [l for _, l in pairs], kb.policy)
    for r in rules:
        kb.update_confidence(r)
    e["rules"], e["default"] = rules, default or e["default"]
    # meaning confidence: evidence for each meaning from both sides.
    # A use supports its meaning when a rule fires and agrees, or - where no
    # specific rule speaks - when its vector sits clearly inside the meaning.
    # It counts against when a rule fires and disagrees, or the vector is torn.
    from .rules import predict
    margins = use_margins(kb, memory, word)
    agree, disagree = Counter(), Counter()
    for i, (f, l) in enumerate(zip(it["feats"], it["labels"])):
        if l not in active:
            continue
        pred, ri = predict(rules, e["default"], f)
        if ri is not None:
            (agree if pred == l else disagree)[l] += 1
        else:
            (agree if margins[i] >= kb.policy["clear_margin"] else disagree)[l] += 1
    for k, s in e["senses"].items():
        s["alpha"], s["beta"] = float(agree[k]), float(disagree[k])
        kb.update_confidence(s)


def use_margins(kb, memory, word):
    """For each remembered use: similarity to its meaning minus the next best."""
    it = memory.items[word]
    keys = [k for k in kb.senses(word) if kb.centroid(word, k) is not None]
    if len(keys) < 2 or f"m|{word}" not in kb.arrays:
        return np.ones(len(it["labels"]))
    X = unit(represent(kb, memory.raw(word)) - kb.arrays[f"m|{word}"])
    S = np.sort(X @ np.stack([kb.centroid(word, k) for k in keys]).T, 1)
    return S[:, -1] - S[:, -2]


# ------------------------------------------------------------ the build -------
def build(rounds_after=0, verbose=True):
    t0 = time.time()
    kb = KB.from_seed()
    p = kb.policy
    words = kb.words()
    log(f"base: {len(words)} function words, "
        f"{sum(len(e['senses']) for e in words.values())} first-guess meanings")
    rows = build_corpus()
    finder = SpanFinder(kb.form_map())
    log(f"corpus: {len(rows)} sentences")

    # frequencies over everything; selection from the build pool
    freq = Counter()
    for r in rows:
        for _, _, w in finder.find(tokenize(r["text"])):
            freq[w] += 1
    for w, e in kb.data["words"].items():
        e["freq"] = int(freq.get(w, 0))
    counts = Counter()
    found = find_occurrences([r for r in rows if r["pool"] == "build"], finder, counts, p["build_cap_per_word"])
    log(f"selected {len(found)} sentences, {sum(counts.values())} uses of {len(counts)} words")

    enc = Encoder()
    seed_raw = encode_seeds(enc, kb)
    with open(CACHE / "seed_raw.pkl", "wb") as f:
        pickle.dump(seed_raw, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"encoded {sum(len(v) for v in seed_raw.values())} base example sentences")

    memory = Memory()
    rng = random.Random(0)
    for w, raw, feats, text in encode_occurrences(enc, found, verbose):
        memory.add(w, raw, feats, text, p["memory_cap_per_word"], rng)
    memory.save()
    log(f"memory: {sum(len(it['raw']) for it in memory.items.values())} uses")

    words = sorted(kb.words())
    new = fit_words(kb, memory, seed_raw, words)
    finalize(kb, memory, words, new)
    kb.data["stats"] = {"build_seconds": round(time.time() - t0), "build_sentences": len(found),
                        "corpus_sentences": len(rows)}
    kb.edit("build", "kb", f"first reading done: {len(found)} sentences", actor="learner")
    kb.save()
    memory.save()
    log(f"built in {time.time() - t0:.0f}s; {len(new)} new meanings discovered")
    return kb, memory, seed_raw


def load_state():
    kb = KB.load()
    memory = Memory.load()
    with open(CACHE / "seed_raw.pkl", "rb") as f:
        seed_raw = pickle.load(f)
    return kb, memory, seed_raw
