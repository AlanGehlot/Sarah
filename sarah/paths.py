"""Where everything lives on disk."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SARAH_DATA", ROOT / "data"))
MODEL_DIR = DATA / "models" / "bert-base-uncased"
CORPORA = DATA / "corpora"
NLTK_DATA = DATA / "nltk_data"
CACHE = Path(os.environ.get("SARAH_CACHE", DATA / "cache"))
SEED_DIR = Path(__file__).resolve().parent / "base" / "seed"
STRUCTURES = Path(__file__).resolve().parent / "base" / "structures.json"
OUTPUT = Path(os.environ.get("SARAH_OUTPUT", ROOT / "output"))
KB_DIR = OUTPUT / "kb"


def setup_nltk():
    import nltk
    if str(NLTK_DATA) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DATA))
