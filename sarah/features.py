"""Context features of a function-word occurrence, in readable form.

These are what the AI's rules are written in: the part of speech around the
word, the kind of thing that follows it (WordNet's top-level semantic class,
e.g. noun.time, noun.state), the kind of word it attaches to, its position.
"""
from functools import lru_cache

from .paths import setup_nltk

COARSE = {
    "NN": "NOUN", "NNS": "NOUN", "NNP": "PROPN", "NNPS": "PROPN",
    "VB": "VERB_base", "VBD": "VERB_past", "VBG": "VERB_ing", "VBN": "VERB_pp",
    "VBP": "VERB_pres", "VBZ": "VERB_pres", "MD": "MODAL",
    "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ", "RB": "ADV", "RBR": "ADV", "RBS": "ADV",
    "DT": "DET", "PDT": "DET", "WDT": "DET", "PRP": "PRON", "PRP$": "POSS", "WP": "WH",
    "WP$": "POSS", "WRB": "WH", "IN": "ADP", "TO": "TO", "CC": "CONJ", "CD": "NUM",
    "EX": "EX", "RP": "PART", "UH": "INTJ", "POS": "POS", "FW": "X", "SYM": "X", "LS": "X",
}
CONTENT = {"NOUN", "PROPN", "VERB_base", "VERB_past", "VERB_ing", "VERB_pp", "VERB_pres", "ADJ"}
NOMINAL = {"NOUN", "PROPN", "PRON", "NUM"}
SKIP_TO_HEAD = {"DET", "ADJ", "POSS", "ADV", "NUM", "POS"}
FINITE = {"VERB_past", "VERB_pres", "MODAL"}

_tagger = None


def tagger():
    global _tagger
    if _tagger is None:
        setup_nltk()
        from nltk.tag.perceptron import PerceptronTagger
        _tagger = PerceptronTagger(lang="eng")
    return _tagger


def pos_tags(tokens):
    return [t for _, t in tagger().tag([w for w, _, _ in tokens])] if tokens else []


def coarse(tag, tok):
    if not tok[0].isalnum() and tok not in ("n't",) and not tok.startswith("'"):
        return "PUNCT"
    return COARSE.get(tag, "X")


@lru_cache(maxsize=200000)
def lexname(word, pos):
    """WordNet top-level class of the most frequent sense, e.g. noun.time."""
    setup_nltk()
    from nltk.corpus import wordnet as wn
    w = word.lower()
    if pos == "NUM":
        return "year" if (w.isdigit() and len(w) == 4 and w[0] in "12") else "number"
    if pos == "PROPN":
        return "name"
    if pos == "PRON":
        return "pronoun"
    wpos = {"NOUN": wn.NOUN, "ADJ": wn.ADJ}.get(pos, wn.VERB if pos.startswith("VERB") else None)
    if wpos is None:
        return None
    lemma = wn.morphy(w, wpos) or w
    syns = wn.synsets(lemma, wpos)
    if not syns:
        return None
    return syns[0].lexname()


@lru_cache(maxsize=200000)
def lemma(word, pos):
    setup_nltk()
    from nltk.corpus import wordnet as wn
    w = word.lower()
    wpos = {"NOUN": wn.NOUN, "ADJ": wn.ADJ}.get(pos, wn.VERB if pos.startswith("VERB") else None)
    if wpos is None:
        return w
    return wn.morphy(w, wpos) or w


def occurrence_features(tokens, tags, i, j):
    """Features for the function word spanning tokens[i:j]."""
    words = [t for t, _, _ in tokens]
    cpos = [coarse(tags[k], words[k]) for k in range(len(words))]
    f = {"self=" + tags[i]}
    if j - i == 1 and words[i][0].isupper() and i > 0 and cpos[i - 1] != "PUNCT":
        f.add("capitalized")
    # left context
    if i == 0 or (i == 1 and cpos[0] == "PUNCT"):
        f.add("first")
    if i > 0:
        f.add("L1=" + words[i - 1].lower())
        f.add("L1pos=" + cpos[i - 1])
    # right context
    n = len(words)
    if j >= n or cpos[j] == "PUNCT":
        f.add("last")
    if j < n:
        f.add("R1=" + words[j].lower())
        f.add("R1pos=" + cpos[j])
        if j + 1 < n:
            f.add(f"R2pos={cpos[j]}+{cpos[j + 1]}")
    # head of what follows (object)
    k = j
    while k < n and k < j + 5 and cpos[k] in SKIP_TO_HEAD and not (cpos[k] == "NUM" and (k + 1 >= n or cpos[k + 1] not in NOMINAL)):
        k += 1
    if k < n and k < j + 6 and cpos[k] in NOMINAL | {"VERB_ing"}:
        ln = lexname(words[k], cpos[k])
        f.add("objpos=" + cpos[k])
        if ln:
            f.add("obj=" + ln)
        f.add("objw=" + lemma(words[k], cpos[k]))
    # clause after it: subject followed by a finite verb before any preposition
    for k in range(j, min(n, j + 6)):
        if cpos[k] in FINITE and k > j and cpos[k - 1] in NOMINAL | {"ADJ", "ADV"}:
            f.add("Rclause")
            break
        if cpos[k] in ("ADP", "PUNCT", "CONJ"):
            break
    # governor: nearest content word to the left
    for k in range(i - 1, max(-1, i - 6), -1):
        if cpos[k] == "PUNCT":
            break
        if cpos[k] in CONTENT:
            f.add("govpos=" + cpos[k])
            ln = lexname(words[k], cpos[k])
            if ln:
                f.add("gov=" + ln)
            f.add("govw=" + lemma(words[k], cpos[k]))
            break
    return f


# --- turning features into plain English -------------------------------------
LEX_PHRASE = {
    "noun.time": "a time word", "noun.location": "a place word", "noun.state": "a state or condition",
    "noun.act": "an action word", "noun.person": "a person word", "noun.group": "a group or organisation",
    "noun.quantity": "an amount or measure", "noun.artifact": "a man-made object",
    "noun.communication": "a communication word", "noun.cognition": "an idea or knowledge word",
    "noun.attribute": "a quality word", "noun.event": "an event word", "noun.feeling": "a feeling word",
    "noun.substance": "a substance or material", "noun.object": "a natural object", "noun.body": "a body part",
    "noun.food": "a food word", "noun.animal": "an animal", "noun.plant": "a plant", "noun.possession": "money or possessions",
    "noun.process": "a process", "noun.relation": "a relation word", "noun.shape": "a shape word",
    "noun.motive": "a motive", "noun.phenomenon": "a phenomenon", "noun.Tops": "a general noun",
    "year": "a year", "number": "a number", "name": "a name", "pronoun": "a pronoun",
    "verb.motion": "a motion verb", "verb.communication": "a speaking verb", "verb.cognition": "a thinking verb",
    "verb.change": "a change verb", "verb.possession": "a having/giving verb", "verb.social": "a social verb",
    "verb.stative": "a being/state verb", "verb.creation": "a making verb", "verb.contact": "a touching verb",
    "verb.perception": "a perceiving verb", "verb.emotion": "a feeling verb", "verb.competition": "a competing verb",
    "verb.consumption": "an eating verb", "verb.body": "a body verb", "verb.weather": "a weather verb",
}
POS_PHRASE = {
    "NOUN": "a noun", "PROPN": "a name", "VERB_base": "a base-form verb", "VERB_past": "a past-tense verb",
    "VERB_ing": "an -ing verb", "VERB_pp": "a past participle", "VERB_pres": "a present-tense verb",
    "MODAL": "a modal verb", "ADJ": "an adjective", "ADV": "an adverb", "DET": "a determiner",
    "PRON": "a pronoun", "POSS": "a possessive", "WH": "a wh-word", "ADP": "a preposition", "TO": "'to'",
    "CONJ": "a conjunction", "NUM": "a number", "EX": "existential 'there'", "PART": "a particle",
    "PUNCT": "punctuation", "POS": "possessive 's", "INTJ": "an interjection", "X": "a symbol",
}
SELF_PHRASE = {
    "IN": "it acts as a preposition/subordinator", "RP": "it acts as a verb particle", "TO": "it acts as 'to'",
    "DT": "it acts as a determiner", "WDT": "it acts as a wh-determiner", "RB": "it acts as an adverb",
    "CC": "it acts as a conjunction", "MD": "it acts as a modal", "PRP": "it acts as a pronoun",
    "PRP$": "it acts as a possessive", "NN": "it acts as a noun", "NNS": "it acts as a noun",
    "NNP": "it is capitalised like a name", "VB": "it acts as a verb", "VBD": "it acts as a past verb",
    "VBZ": "it acts as a verb", "VBP": "it acts as a verb", "VBN": "it acts as a participle",
    "VBG": "it acts as an -ing verb", "JJ": "it acts as an adjective", "CD": "it acts as a number",
    "WP": "it acts as a wh-pronoun", "WRB": "it acts as a wh-adverb", "EX": "it acts as existential 'there'",
    "PDT": "it acts as a predeterminer", "UH": "it acts as an interjection",
}


def describe(feat):
    key, _, val = feat.partition("=")
    if feat == "first":
        return "at the start of the sentence"
    if feat == "last":
        return "at the end of a clause"
    if feat == "Rclause":
        return "before a whole clause (subject + verb)"
    if feat == "capitalized":
        return "capitalised mid-sentence"
    if key == "self":
        return SELF_PHRASE.get(val, f"tagged {val}")
    if key == "L1":
        return f"right after '{val}'"
    if key == "R1":
        return f"right before '{val}'"
    if key == "L1pos":
        return f"right after {POS_PHRASE.get(val, val)}"
    if key == "R1pos":
        return f"right before {POS_PHRASE.get(val, val)}"
    if key == "R2pos":
        a, b = val.split("+")
        return f"before {POS_PHRASE.get(a, a)} then {POS_PHRASE.get(b, b)}"
    if key == "obj":
        return f"before {LEX_PHRASE.get(val, val)}"
    if key == "objpos":
        return f"followed by {POS_PHRASE.get(val, val)}"
    if key == "objw":
        return f"with '{val}' after it"
    if key == "gov":
        return f"attached to {LEX_PHRASE.get(val, val)}"
    if key == "govpos":
        return f"attached to {POS_PHRASE.get(val, val)}"
    if key == "govw":
        return f"after '{val}'"
    return feat
