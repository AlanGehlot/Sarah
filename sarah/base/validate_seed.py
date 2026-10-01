"""Validate the seed lexicon files in sarah/base/seed/*.json.

Usage: python -m sarah.base.validate_seed [file ...]
"""
import json
import re
import sys
from pathlib import Path

SEED_DIR = Path(__file__).parent / "seed"
BRACKET = re.compile(r"\[([^\[\]]+)\]")
KEY = re.compile(r"^[a-z][a-z0-9_]*$")


def validate_file(path):
    errors, n_words, n_senses, n_examples = [], 0, 0, 0
    data = json.loads(Path(path).read_text())
    seen = set()
    for e in data.get("entries", []):
        w = e.get("word")
        n_words += 1
        if not w or w != w.lower():
            errors.append(f"{path}: bad word key {w!r}")
            continue
        if w in seen:
            errors.append(f"{path}: duplicate word {w!r}")
        seen.add(w)
        forms = [f.lower() for f in e.get("forms", [])]
        if not forms:
            errors.append(f"{w}: no forms")
        if not e.get("categories"):
            errors.append(f"{w}: no categories")
        keys = set()
        for s in e.get("senses", []):
            n_senses += 1
            k = s.get("key", "")
            if not KEY.match(k) or k in keys:
                errors.append(f"{w}: bad/duplicate sense key {k!r}")
            keys.add(k)
            for field in ("label", "name", "category", "gloss"):
                if not s.get(field):
                    errors.append(f"{w}.{k}: missing {field}")
            exs = s.get("examples", [])
            if len(exs) < 3:
                errors.append(f"{w}.{k}: needs >=3 examples (has {len(exs)})")
            for ex in exs:
                n_examples += 1
                spans = BRACKET.findall(ex)
                if len(spans) != 1:
                    errors.append(f"{w}.{k}: example must have exactly one [..] span: {ex!r}")
                elif " ".join(spans[0].lower().split()) not in forms:
                    errors.append(f"{w}.{k}: bracketed {spans[0]!r} not in forms {forms}: {ex!r}")
        if not e.get("senses"):
            errors.append(f"{w}: no senses")
    return errors, seen, n_words, n_senses, n_examples


def main(argv):
    files = [Path(a) for a in argv] or sorted(SEED_DIR.glob("*.json"))
    all_words, all_errors, totals = {}, [], [0, 0, 0]
    for f in files:
        errs, words, nw, ns, ne = validate_file(f)
        all_errors += errs
        for w in words:
            if w in all_words:
                all_errors.append(f"word {w!r} defined in both {all_words[w]} and {f.name}")
            all_words[w] = f.name
        totals = [totals[0] + nw, totals[1] + ns, totals[2] + ne]
        print(f"{f.name}: {nw} words, {ns} senses, {ne} examples")
    print(f"TOTAL: {totals[0]} words, {totals[1]} senses, {totals[2]} examples")
    for e in all_errors:
        print("ERROR", e)
    print("OK" if not all_errors else f"{len(all_errors)} errors")
    return 1 if all_errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
