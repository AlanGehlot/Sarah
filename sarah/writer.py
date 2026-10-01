"""Step 7b: writing with the understanding the AI has built.

Three ways to write:
  fill    "He died {cause} cold."   -> chooses the function word that expresses
          the requested meaning here ("of"), checked by reading it back.
  insert  "man died cold night"     -> adds the function words a sentence needs.
  write   both: fill meaning slots, then add missing function words.

BERT proposes words that fit the slot; the AI's own meaning map decides which
of them carries the requested meaning (it reads each candidate in place and
keeps the one whose learned meaning matches).
"""
import re

import numpy as np

from .learn import represent
from .reader import Reader
from .senses import unit

SLOT = re.compile(r"\{([^{}]*)\}|___")
ALIASES = {
    "cause": "Explanation", "reason": "Explanation", "because": "Explanation", "time": "Time", "when": "Time",
    "place": "Locus", "location": "Locus", "where": "Locus", "destination": "Goal", "goal": "Goal", "to": "Goal",
    "source": "Source", "from": "Source", "origin": "Source", "purpose": "Purpose", "owner": "Possessor",
    "possession": "Possessor", "possessor": "Possessor", "part": "PartPortion", "whole": "Whole",
    "topic": "Topic", "about": "Topic", "instrument": "Instrument", "tool": "Instrument", "means": "Means",
    "company": "Accompanier", "with": "Accompanier", "manner": "Manner", "contrast": "Contrast",
    "condition": "Condition", "if": "Condition", "concession": "Concession", "addition": "Addition",
    "and": "Addition", "alternative": "Alternative", "or": "Alternative", "result": "Result",
    "future": "Prediction", "prediction": "Prediction", "ability": "Ability", "permission": "Permission",
    "obligation": "Obligation", "necessity": "Necessity", "possibility": "Possibility",
    "definite": "Definite", "indefinite": "Indefinite", "negation": "Negative", "not": "Negative",
    "comparison": "ComparisonRef", "than": "ComparisonRef", "duration": "Duration", "start": "StartTime",
    "since": "StartTime", "end": "EndTime", "until": "EndTime", "beneficiary": "Beneficiary", "for": "Beneficiary",
    "recipient": "Recipient", "agent": "Agent", "by": "Agent", "direction": "Direction", "path": "Path",
    "through": "Path", "extent": "Extent", "frequency": "Frequency", "material": "Stuff", "stuff": "Stuff",
    "instead": "InsteadOf", "approximately": "Approximator", "approx": "Approximator", "rate": "RateUnit",
    "per": "RateUnit", "infinitive": "Infinitive", "past": "PastTense", "perfect": "Perfect",
    "progressive": "Progressive", "passive": "Passive", "copula": "Copula", "degree": "Degree",
}


class Writer:
    def __init__(self, kb, enc):
        self.kb, self.enc = kb, enc
        self.reader = Reader(kb, enc)
        self.single, self.multi = {}, []
        for w, e in kb.words().items():
            for f in e["forms"]:
                if f.startswith("'") or f == "n't":
                    continue
                ids = enc.token_ids(f)
                if len(ids) == 1:
                    self.single.setdefault(ids[0], f)
                elif len(ids) == 2:
                    self.multi.append((f, ids))
        self.single_ids = np.array(sorted(self.single))
        self.labels = sorted({s["label"] for e in kb.words().values() for s in e["senses"].values()})

    def resolve(self, name):
        if not name:
            return None
        low = name.strip().lower()
        for lab in self.labels:
            if lab.lower() == low:
                return lab
        if low in ALIASES:
            return ALIASES[low]
        raise ValueError(f"unknown meaning '{name}'. Known labels: {', '.join(self.labels)}")

    # ---- candidates for one slot -----------------------------------------------------
    def _candidates(self, left, right, top):
        lp1 = self.enc.mask_scores([f"{left}[MASK]{right}"])[0][0]
        cands = [(self.single[int(i)], float(lp1[i])) for i in self.single_ids]
        if self.multi:
            two = self.enc.mask_scores([f"{left}[MASK] [MASK]{right}"])[0]
            for f, (a, b) in self.multi:
                cands.append((f, float(two[0][a] + two[1][b])))
        cands.sort(key=lambda x: -x[1])
        return cands[:top]

    def _meaning_of(self, text, start, end, form):
        """Read the candidate in place: P(label) over its meanings."""
        kb = self.kb
        word = self.reader.finder.find([(form, 0, 0)] if " " not in form else
                                       [(t, 0, 0) for t in form.split()])
        if not word:
            return {}, None
        w = word[0][2]
        keys = [k for k, s in kb.data["words"][w]["senses"].items() if s["active"] and kb.centroid(w, k) is not None]
        if not keys:
            return {}, w
        raw = self.enc.encode_spans([text], [[(start, end)]])[0][0]
        x = unit(represent(kb, raw[None]) - kb.arrays[f"m|{w}"])[0]
        sims = np.array([x @ kb.centroid(w, k) for k in keys])
        p = np.exp((sims - sims.max()) / 0.05)
        p /= p.sum()
        out = {}
        for k, pk in zip(keys, p):
            lab = kb.data["words"][w]["senses"][k]["label"]
            out[lab] = out.get(lab, 0.0) + float(pk)
        best = keys[int(np.argmax(sims))]
        return out, (w, best)

    def fill(self, template, top=15):
        beta = self.kb.policy["writer_sense_weight"]
        slots = list(SLOT.finditer(template))
        text = template
        choices = []
        for _ in slots:
            m = SLOT.search(text)
            label = self.resolve(m.group(1)) if m.group(1) else None
            left = text[:m.start()]
            right = SLOT.sub("[MASK]", text[m.end():])
            cands = self._candidates(left, right, top)
            scored = []
            for form, lp in cands:
                if label is None:
                    scored.append((lp, form, None, None))
                    continue
                cand_text = left + form + right
                dist, sense = self._meaning_of(cand_text, len(left), len(left) + len(form), form)
                pl = dist.get(label, 0.0)
                scored.append((lp + beta * np.log(pl + 1e-3), form, pl, sense))
            scored.sort(key=lambda x: -x[0])
            best = scored[0]
            choices.append({"slot": m.group(0), "label": label, "chosen": best[1],
                            "p_label": None if best[2] is None else round(best[2], 3),
                            "sense": best[3], "alternatives": [s[1] for s in scored[1:5]]})
            text = left + best[1] + text[m.end():]
        return text, choices

    def insert(self, skeleton, max_insert=10):
        words = skeleton.split()
        thr = self.kb.policy["insert_threshold"]
        added = []
        for _ in range(max_insert):
            texts = [" ".join(words[:g] + ["[MASK]"] + words[g:]) for g in range(len(words) + 1)]
            scores = self.enc.mask_scores(texts, subset=self.single_ids)
            best = None
            for g, sc in enumerate(scores):
                lp = sc[0]
                i = int(np.argmax(lp))
                if best is None or lp[i] > best[0]:
                    best = (float(lp[i]), g, self.single[int(self.single_ids[i])])
            if best[0] < thr:
                break
            words.insert(best[1], best[2])
            added.append((best[2], round(best[0], 2)))
        out = " ".join(words)
        out = re.sub(r"\s+([.,;:!?])", r"\1", out)
        return out[:1].upper() + out[1:], added

    def write(self, text, insert=True):
        filled, choices = self.fill(text) if SLOT.search(text) else (text, [])
        added = []
        if insert:
            filled, added = self.insert(filled)
        reading = self.reader.read(filled)
        return {"text": filled, "choices": choices, "inserted": added, "reading": reading}
