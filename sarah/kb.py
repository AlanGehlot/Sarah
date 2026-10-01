"""The knowledge base: everything the AI knows, all of it editable.

Nothing in here is frozen. The base lexicon (300+ function words and their
first-guess meanings), the structures they form, the learned meanings
(clusters), the rules, the confidence scores, the vectors, the encoder layer
weights and adapter, the policy that decides how the AI checks and corrects
itself, and the objective it uses to judge its own edits: all of it is data
here, and every change goes through `edit()` so it is logged with a reason.
"""
import copy
import json
import math
from pathlib import Path

import numpy as np

from .encoder import STORED_LAYERS
from .paths import KB_DIR, SEED_DIR, STRUCTURES

DEFAULT_POLICY = {
    # reading
    "build_cap_per_word": 300,      # occurrences per word read in the first pass
    "memory_cap_per_word": 400,     # occurrences per word kept in memory
    "round_sentences": 3000,        # sentences read per self-correction round
    "round_cap_per_word": 60,       # new occurrences per word per round
    # forming meanings
    "seed_centering": "corpus",     # how seed prototypes are centred: "corpus" or "own"
    "seed_anchor_weight": 60.0,     # a base prototype counts as this many uses (chosen on STREUSLE dev)
    "kmeans_iters": 8,
    "split_min_size": 12,
    "split_silhouette": 0.10,
    "split_stability": 0.55,
    "split_feature_acc": 0.68,
    "merge_similarity": 0.80,       # centres this similar are always merged
    "distinct_check_similarity": 0.0,  # pairs above this must prove they are distinct
    "distinct_silhouette": 0.02,
    "distinct_feature_acc": 0.62,
    "distinct_min_size": 8,
    "base_needs_feature": False,    # must two base meanings also differ in a readable feature?
    "feature_z": 3.0,               # how clear a context difference must be (z-score)
    "max_senses_per_word": 12,
    "variant_similarity": 0.35,     # a new meaning this close to a base meaning is a variant of it
    "label_min_similarity": 0.3,
    "sense_min_support": 4,
    "min_word_occurrences": 12,
    # rules
    "rule_min_support": 5,
    "rule_min_precision": 0.7,
    "rule_max_per_word": 10,
    "rule_revise_below": 0.55,
    "rule_min_evidence": 8,
    # confidence
    "confidence_method": "wilson",  # "wilson" (cautious) or "mean"
    "prior_alpha": 1.0,
    "prior_beta": 1.0,
    "evidence_decay": 1.0,          # multiply old evidence by this each round
    "clear_margin": 0.1,            # a use is clearly inside a meaning by this similarity margin
    # self-correction
    "novel_quantile": 0.02,         # occurrences less similar than this quantile are "novel"
    "novel_min_points": 25,
    "relabel_margin": 0.3,
    "relabel_base": False,          # may the label check relabel meanings that came from the base?
    "relabel_min_similarity": 0.5,
    "relabel_min_support": 40,
    "max_relabels_per_round": 5,
    "lexicon_min_uses": 100,
    "lexicon_function_ratio_min": 0.15,
    "lexicon_add_min_count": 40,
    "lexicon_add_closed_ratio": 0.85,
    "lexicon_add_min_ratio_of_corpus": 0.0,
    "centroid_rate": 0.5,           # how far centroids move toward new evidence each round
    # writing
    "writer_sense_weight": 1.0,
    "insert_threshold": -2.5,       # log-prob a function word needs to be inserted
    # self-editing
    "meta_candidates": 4,
    "meta_min_gain": 0.002,
}

DEFAULT_CHECKS = [
    {"name": "rule_agreement", "enabled": True,
     "doc": "a rule and the vectors must agree; disagreement lowers the rule's confidence"},
    {"name": "revise_rules", "enabled": True,
     "doc": "rules whose confidence falls below policy.rule_revise_below are re-learned or deleted"},
    {"name": "novelty", "enabled": True,
     "doc": "uses that fit no meaning are collected; enough similar ones become a new meaning"},
    {"name": "split_merge", "enabled": True,
     "doc": "meanings are split when they hide two groups and merged when they are the same"},
    {"name": "label_consistency", "enabled": True,
     "doc": "a meaning's label must match how that label behaves across all other words"},
    {"name": "lexicon_audit", "enabled": True,
     "doc": "words that rarely act as function words are dropped; new function-like words are added"},
    {"name": "structure_audit", "enabled": True,
     "doc": "each word's categories must match the structures it actually forms"},
]

DEFAULT_OBJECTIVE = {
    # How the AI scores itself on held-out text it never learned from.
    "w_agreement": 1.0,   # its rules and its vectors agree on unseen sentences
    "w_separation": 1.0,  # unseen uses sit clearly inside one meaning (silhouette-like margin)
    "w_writing": 1.0,     # given a meaning, it can write the right function word back
}


def confidence(alpha, beta, method="wilson"):
    n = alpha + beta
    if n <= 0:
        return 0.0
    p = alpha / n
    if method == "mean":
        return p
    z = 1.0
    return max(0.0, (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


class KB:
    def __init__(self, data, arrays=None, log=None):
        self.data = data
        self.arrays = arrays or {}
        self.log = log or []

    # ---- creation ------------------------------------------------------------
    @classmethod
    def from_seed(cls):
        words, structures = {}, json.loads(Path(STRUCTURES).read_text())
        for path in sorted(Path(SEED_DIR).glob("*.json")):
            group = json.loads(path.read_text())
            for e in group["entries"]:
                senses = {}
                for s in e["senses"]:
                    senses[s["key"]] = {
                        "key": s["key"], "label": s["label"], "name": s["name"], "category": s["category"],
                        "gloss": s["gloss"], "seed_examples": s["examples"], "origin": "seed",
                        "active": True, "support": 0, "alpha": 0.0, "beta": 0.0, "confidence": 0.0,
                        "cohesion": 0.0, "examples": [], "created_round": 0, "history": [],
                    }
                words[e["word"]] = {
                    "forms": sorted(set(f.lower() for f in e["forms"])), "categories": e["categories"],
                    "group": group["group"], "active": True, "origin": "seed", "freq": 0,
                    "senses": senses, "rules": [], "default": e["senses"][0]["key"],
                    "pos_counts": {}, "structure_fit": {}, "n_seen": 0,
                }
        data = {
            "version": 1, "round": 0, "words": words, "structures": structures,
            "policy": copy.deepcopy(DEFAULT_POLICY), "checks": copy.deepcopy(DEFAULT_CHECKS),
            "objective": copy.deepcopy(DEFAULT_OBJECTIVE),
            "encoder": {"stored_layers": list(STORED_LAYERS), "layer_weights": [0, 0, 1, 1, 1],
                        "adapter": None},
            "labels": {}, "candidates": {}, "history": [],
        }
        kb = cls(data)
        kb.edit("create", "kb", "started from the seed base", actor="base",
                words=len(words), senses=sum(len(w["senses"]) for w in words.values()))
        return kb

    # ---- persistence -----------------------------------------------------------
    def save(self, directory=KB_DIR):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "kb.json").write_text(json.dumps(self.data, indent=1, ensure_ascii=False))
        np.savez_compressed(directory / "vectors.npz",
                            **{k: v.astype(np.float16) for k, v in self.arrays.items()})
        with open(directory / "changelog.jsonl", "w", encoding="utf-8") as f:
            for e in self.log:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, directory=KB_DIR):
        directory = Path(directory)
        data = json.loads((directory / "kb.json").read_text())
        for k, v in DEFAULT_POLICY.items():      # settings added in newer versions
            data["policy"].setdefault(k, v)
        for k, v in DEFAULT_OBJECTIVE.items():
            data["objective"].setdefault(k, v)
        arrays = {}
        if (directory / "vectors.npz").exists():
            with np.load(directory / "vectors.npz") as z:
                arrays = {k: z[k].astype(np.float32) for k in z.files}
        log = []
        if (directory / "changelog.jsonl").exists():
            log = [json.loads(line) for line in (directory / "changelog.jsonl").read_text().splitlines() if line]
        return cls(data, arrays, log)

    def copy(self):
        return KB(copy.deepcopy(self.data), {k: v.copy() for k, v in self.arrays.items()}, list(self.log))

    # ---- the one door for every change ------------------------------------------
    def edit(self, kind, target, reason, actor="learner", **detail):
        entry = {"round": self.data["round"], "actor": actor, "kind": kind, "target": target, "reason": reason}
        entry.update(detail)
        self.log.append(entry)
        return entry

    def get(self, path):
        node = self.data
        for p in path.split("."):
            node = node[int(p)] if isinstance(node, list) else node[p]
        return node

    def set(self, path, value, reason, actor="learner"):
        parts = path.split(".")
        node = self.data
        for p in parts[:-1]:
            node = node[int(p)] if isinstance(node, list) else node[p]
        last = int(parts[-1]) if isinstance(node, list) else parts[-1]
        old = node[last] if (isinstance(node, list) or last in node) else None
        node[last] = value
        self.edit("set", path, reason, actor, old=old, new=value)

    # ---- convenient views ---------------------------------------------------------
    @property
    def policy(self):
        return self.data["policy"]

    def check_on(self, name):
        return any(c["name"] == name and c["enabled"] for c in self.data["checks"])

    def words(self, active_only=True):
        return {w: e for w, e in self.data["words"].items() if e["active"] or not active_only}

    def form_map(self):
        out = {}
        for w, e in self.words().items():
            for f in e["forms"]:
                out[f] = w
        return out

    def senses(self, word, active_only=True):
        return {k: s for k, s in self.data["words"][word]["senses"].items() if s["active"] or not active_only}

    def centroid(self, word, key):
        return self.arrays.get(f"c|{word}|{key}")

    def set_centroid(self, word, key, vec):
        self.arrays[f"c|{word}|{key}"] = np.asarray(vec, dtype=np.float32)

    def update_confidence(self, sense_or_rule):
        p = self.policy
        a = sense_or_rule["alpha"] + p["prior_alpha"]
        b = sense_or_rule["beta"] + p["prior_beta"]
        sense_or_rule["confidence"] = round(confidence(a, b, p["confidence_method"]), 4)
        return sense_or_rule["confidence"]
