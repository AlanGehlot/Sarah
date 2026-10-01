"""Step 7a: reading. Understand every function word in a sentence.

For each function word the AI decides its meaning twice - from the BERT
vector (nearest learned meaning) and from its readable rules - and reports
both, plus the structure the word builds (what it links to what).
With learn=True the sentence is also remembered and the evidence updated,
so the AI keeps refining while it reads.
"""
import random

import numpy as np

from .features import occurrence_features, pos_tags
from .learn import represent
from .rules import predict, rule_text
from .senses import unit
from .text import SpanFinder, tokenize


class Reader:
    def __init__(self, kb, enc, memory=None):
        self.kb, self.enc, self.memory = kb, enc, memory
        self.finder = SpanFinder(kb.form_map())

    def read(self, sentence, learn=False):
        kb = self.kb
        toks = tokenize(sentence)
        spans = self.finder.find(toks)
        tags = pos_tags(toks)
        charspans = [(toks[i][1], toks[j - 1][2]) for i, j, _ in spans]
        raw = self.enc.encode_spans([sentence], [charspans])[0] if spans else []
        words_out = []
        for n, (i, j, w) in enumerate(spans):
            e = kb.data["words"][w]
            feats = occurrence_features(toks, tags, i, j)
            keys = [k for k, s in e["senses"].items() if s["active"] and kb.centroid(w, k) is not None]
            if not keys or np.isnan(raw[n]).any():
                continue
            x = unit(represent(kb, raw[n][None]) - kb.arrays[f"m|{w}"])[0]
            sims = np.array([float(x @ kb.centroid(w, k)) for k in keys])
            order = np.argsort(-sims)
            vk = keys[order[0]]
            rk, ri = predict(e["rules"], e["default"], feats)
            s = e["senses"][vk]
            margin = float(sims[order[0]] - sims[order[1]]) if len(keys) > 1 else 1.0
            out = {
                "word": sentence[charspans[n][0]:charspans[n][1]], "entry": w, "position": (i, j),
                "sense": vk, "label": s["label"], "name": s["name"], "gloss": s["gloss"],
                "category": s["category"], "sense_confidence": s["confidence"],
                "vector": {"sense": vk, "similarity": round(float(sims[order[0]]), 3), "margin": round(margin, 3),
                           "runner_up": keys[order[1]] if len(keys) > 1 else None},
                "rule": None, "agree": rk == vk,
            }
            if ri is not None:
                r = e["rules"][ri]
                out["rule"] = {"sense": rk, "text": rule_text(w, r, e["senses"][rk]["name"]),
                               "confidence": r["confidence"]}
            else:
                out["rule"] = {"sense": rk, "text": f"no specific rule fired; default meaning of '{w}' is {rk}",
                               "confidence": None}
            out["structure"] = self._structure(e, s, feats, toks, i, j)
            words_out.append(out)
            if learn and self.memory is not None:
                self._learn(w, raw[n], feats, sentence, charspans[n], vk, rk, ri)
        return {"sentence": sentence, "words": words_out,
                "relations": [o["structure"] for o in words_out if o["structure"]]}

    def _structure(self, e, s, feats, toks, i, j):
        st = self.kb.data["structures"].get(s["category"], {})
        rel = st.get("relation")
        get = lambda pre: next((f[len(pre):] for f in feats if f.startswith(pre)), None)
        gov, obj = get("govw="), get("objw=")
        nxt = toks[j][0] if j < len(toks) else None
        w = " ".join(t for t, _, _ in toks[i:j])
        lab = s["label"]
        if rel == "link":
            return f"{gov or '(start)'} --{w}:{lab}--> {obj or nxt or '(end)'}"
        if rel == "clause_link":
            return f"[main clause] <--{w}:{lab}-- [clause starting '{nxt}']"
        if rel == "mark_np":
            return f"{w}:{lab} marks the noun phrase headed by '{obj or nxt}'"
        if rel == "mark_vp":
            return f"{w}:{lab} marks the verb phrase starting '{nxt}'"
        if rel == "link_subject":
            return f"subject --{w}:{lab}--> '{nxt}'"
        if rel == "coordinate":
            return f"'{toks[i - 1][0] if i else ''}' + {w}:{lab} + '{nxt}'"
        if rel == "refer":
            return f"{w} refers ({lab})"
        if rel == "negate":
            return f"NOT applies to '{nxt}'"
        if rel == "modify":
            return f"{w}:{lab} modifies '{nxt}'"
        if rel == "describe":
            return f"'{gov}' <--{w}:{lab}-- [describing clause]"
        if rel == "verb_part":
            return f"phrasal verb '{gov} {w}'"
        if rel == "exist":
            return "EXISTS: " + (obj or nxt or "")
        return None

    def _learn(self, w, raw, feats, sentence, span, vk, rk, ri):
        kb = self.kb
        e = kb.data["words"][w]
        if ri is not None:
            r = e["rules"][ri]
            r["alpha" if rk == vk else "beta"] += 1
            kb.update_confidence(r)
        s = e["senses"][vk]
        if ri is not None:
            s["alpha" if rk == vk else "beta"] += 1
        kb.update_confidence(s)
        text = sentence[:span[0]] + "[" + sentence[span[0]:span[1]] + "]" + sentence[span[1]:]
        idx = self.memory.add(w, raw, feats, text, kb.policy["memory_cap_per_word"], random.Random())
        if idx is not None:
            self.memory.items[w]["labels"][idx] = vk


def format_reading(res):
    lines = [res["sentence"], ""]
    for o in res["words"]:
        v, r = o["vector"], o["rule"]
        lines.append(f"  {o['word']:<12} = {o['label']:<14} {o['name']}")
        if o["gloss"]:
            lines.append(f"  {'':<12}   meaning : {o['gloss']}")
        lines.append(f"  {'':<12}   vector  : nearest meaning '{v['sense']}' (similarity {v['similarity']}, "
                     f"margin {v['margin']} over '{v['runner_up']}')")
        conf = f" (rule confidence {r['confidence']:.2f})" if r["confidence"] is not None else ""
        lines.append(f"  {'':<12}   rule    : {r['text']}{conf} -> "
                     f"{'agrees' if o['agree'] else 'DISAGREES (sense ' + r['sense'] + ')'}")
        lines.append(f"  {'':<12}   meaning confidence {o['sense_confidence']:.2f}")
    if res["relations"]:
        lines += ["", "  structure:"] + [f"    {x}" for x in res["relations"]]
    return "\n".join(lines)
