"""Reading English text: a slice of Wikipedia plus classic NLTK corpora.

Every sentence gets an id and a source. The sentences are shuffled once and
split into three pools:
  build   - first reading, used to form the initial meanings
  stream  - read later, round by round, to self-correct
  heldout - never learned from; used by the AI to judge its own edits
"""
import json
import random
import re

from .paths import CACHE, CORPORA, setup_nltk
from .text import normalize, tokenize

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
WIKI_FIXES = [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" n't", "n't"), (" 's", "'s"),
              (" 're", "'re"), (" 've", "'ve"), (" 'll", "'ll"), (" 'd", "'d"), (" 'm", "'m"),
              (" ,", ","), (" .", "."), (" ;", ";"), (" :", ":"), (" ?", "?"), (" !", "!"),
              ("( ", "("), (" )", ")"), (" %", "%"), ("$ ", "$")]
BROWN_FIXES = [("`` ", '"'), (" ''", '"'), ("``", '"'), ("''", '"')] + WIKI_FIXES


def _fix(text, fixes):
    for a, b in fixes:
        text = text.replace(a, b)
    return normalize(text)


def _good(sent):
    toks = tokenize(sent)
    if not 6 <= len(toks) <= 60:
        return False
    alpha = sum(1 for t, _, _ in toks if t[0].isalpha())
    if alpha / len(toks) < 0.6:
        return False
    letters = [c for c in sent if c.isalpha()]
    if sum(c.isupper() for c in letters) > 0.5 * len(letters):
        return False
    return "<unk>" not in sent and "[" not in sent


def _split(paragraph):
    return [s.strip() for s in SENT_SPLIT.split(paragraph) if s.strip()]


def read_wikitext():
    for split in ("train", "valid", "test"):
        path = CORPORA / "wikitext-2" / f"{split}.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("="):
                continue
            for s in _split(_fix(line, WIKI_FIXES)):
                yield "wikipedia", s


def read_nltk():
    setup_nltk()
    from nltk.corpus import brown, gutenberg, reuters, webtext
    for words in brown.sents():
        yield "brown", _fix(" ".join(words), BROWN_FIXES)
    for fid in gutenberg.fileids():
        for para in re.split(r"\n\s*\n", gutenberg.raw(fid)):
            for s in _split(normalize(para)):
                yield "gutenberg", s
    for fid in reuters.fileids():
        for para in re.split(r"\n\s*\n|\n    ", reuters.raw(fid)):
            for s in _split(normalize(para)):
                yield "reuters", s
    for fid in webtext.fileids():
        for line in webtext.raw(fid).splitlines():
            for s in _split(normalize(line)):
                yield "webtext", s


def build_corpus(seed=0, heldout_frac=0.04, stream_frac=0.36):
    """Collect, clean, de-duplicate, shuffle and split; cached as JSONL."""
    path = CACHE / "sentences.jsonl"
    if path.exists():
        return load_corpus()
    seen, rows = set(), []
    for src, s in list(read_wikitext()) + list(read_nltk()):
        key = s.lower()
        if key in seen or not _good(s):
            continue
        seen.add(key)
        rows.append({"src": src, "text": s})
    random.Random(seed).shuffle(rows)
    n = len(rows)
    n_held, n_stream = int(n * heldout_frac), int(n * stream_frac)
    for i, r in enumerate(rows):
        r["id"] = i
        r["pool"] = "heldout" if i < n_held else ("stream" if i < n_held + n_stream else "build")
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


def load_corpus():
    with open(CACHE / "sentences.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    from collections import Counter
    rows = build_corpus()
    print(len(rows), Counter(r["src"] for r in rows), Counter(r["pool"] for r in rows))
    words = sum(len(tokenize(r["text"])) for r in rows)
    print("tokens", words)
