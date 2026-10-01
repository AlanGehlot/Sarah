"""Fetch everything Sarah needs to read: an LLM (BERT) and some English text.

Nothing here is large: BERT-base (~440 MB), WikiText-2 (a 2M-word slice of
English Wikipedia), a few classic NLTK corpora, WordNet, a POS tagger and the
STREUSLE gold preposition-sense corpus (used only for evaluation).

    python -m sarah download
"""
import shutil
import urllib.request
import zipfile

from .paths import CORPORA, MODEL_DIR, NLTK_DATA

BERT_BASE = "https://s3.amazonaws.com/models.huggingface.co/bert/bert-base-uncased"
NLTK_BASE = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages"
WIKITEXT2 = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2"
STREUSLE = "https://raw.githubusercontent.com/nert-nlp/streusle/master"

FILES = [
    (f"{BERT_BASE}-pytorch_model.bin", MODEL_DIR / "pytorch_model.bin"),
    (f"{BERT_BASE}-config.json", MODEL_DIR / "config.json"),
    (f"{BERT_BASE}-vocab.txt", MODEL_DIR / "vocab.txt"),
    (f"{WIKITEXT2}/train.txt", CORPORA / "wikitext-2" / "train.txt"),
    (f"{WIKITEXT2}/valid.txt", CORPORA / "wikitext-2" / "valid.txt"),
    (f"{WIKITEXT2}/test.txt", CORPORA / "wikitext-2" / "test.txt"),
    (f"{STREUSLE}/streusle.conllu", CORPORA / "streusle" / "streusle.conllu"),
    (f"{STREUSLE}/LICENSE.txt", CORPORA / "streusle" / "LICENSE.txt"),
]
NLTK_PACKAGES = [
    ("corpora", "brown"), ("corpora", "gutenberg"), ("corpora", "reuters"),
    ("corpora", "webtext"), ("corpora", "wordnet"),
    ("taggers", "averaged_perceptron_tagger_eng"),
]


def fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)


def main():
    for url, dest in FILES:
        fetch(url, dest)
    for kind, name in NLTK_PACKAGES:
        target = NLTK_DATA / kind / name
        if target.exists():
            continue
        z = CORPORA / f"{name}.zip"
        fetch(f"{NLTK_BASE}/{kind}/{name}.zip", z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(NLTK_DATA / kind)
    print("all data present")


if __name__ == "__main__":
    main()
