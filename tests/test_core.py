"""Fast tests for the parts that do not need BERT or the corpora."""
import numpy as np

from sarah.base.validate_seed import main as validate_seed
from sarah.kb import DEFAULT_POLICY, KB, confidence
from sarah.rules import distinguishability, learn_rules, predict
from sarah.senses import fit_word, unit
from sarah.text import SpanFinder, tokenize


def test_tokenize_splits_clitics():
    toks = [t for t, _, _ in tokenize("I don't think it's over, they'll see.")]
    assert toks == ["I", "do", "n't", "think", "it", "'s", "over", ",", "they", "'ll", "see", "."]


def test_span_finder_prefers_longest_match():
    f = SpanFinder({"as": "as", "as well as": "as well as", "of": "of", "because of": "because of",
                    "n't": "not"})
    toks = tokenize("Cats as well as dogs died because of it, as you didn't know.")
    found = [(w, " ".join(t for t, _, _ in toks[i:j])) for i, j, w in f.find(toks)]
    assert found == [("as well as", "as well as"), ("because of", "because of"), ("as", "as"), ("not", "n't")]


def test_seed_lexicon_is_valid_and_large():
    assert validate_seed([]) == 0
    kb = KB.from_seed()
    assert len(kb.data["words"]) >= 300
    assert all(e["senses"] for e in kb.data["words"].values())


def test_every_change_is_logged():
    kb = KB.from_seed()
    n = len(kb.log)
    kb.set("policy.merge_similarity", 0.9, "test", actor="human")
    assert kb.policy["merge_similarity"] == 0.9
    assert kb.log[n]["old"] == DEFAULT_POLICY["merge_similarity"] and kb.log[n]["new"] == 0.9
    # nothing is frozen: even the base lexicon and the checks are editable
    kb.set("words.of.senses", {}, "test", actor="human")
    kb.set("checks.0.enabled", False, "test", actor="human")
    assert not kb.check_on(kb.data["checks"][0]["name"])


def test_confidence_is_cautious_with_little_evidence():
    assert confidence(2, 0) < confidence(20, 0) < 1.0
    assert confidence(5, 5) < 0.5
    assert confidence(5, 5, "mean") == 0.5


def test_rules_learn_and_predict():
    feats = [{"obj=noun.time", "R1pos=DET"}] * 20 + [{"obj=noun.location", "R1pos=DET"}] * 20
    labels = ["time"] * 20 + ["place"] * 20
    rules, default = learn_rules("in", feats, labels, DEFAULT_POLICY)
    assert predict(rules, default, {"obj=noun.time"})[0] == "time"
    assert predict(rules, default, {"obj=noun.location"})[0] == "place"


def test_distinguishability_ignores_chance_and_topic_words():
    rng = np.random.default_rng(0)
    feats = [{f"R1=w{rng.integers(5)}", f"objpos=X{rng.integers(3)}"} for _ in range(30)]
    mask = np.array([i < 15 for i in range(30)])
    acc, _ = distinguishability(feats, mask)
    assert acc == 0.5  # nothing statistically clear, lexical features not allowed


def _blobs(seed=0, n=60, d=32):
    rng = np.random.default_rng(seed)
    a, b = unit(rng.normal(size=d)), unit(rng.normal(size=d))
    X = np.vstack([unit(a + 0.3 * rng.normal(size=(n, d))), unit(b + 0.3 * rng.normal(size=(n, d)))])
    feats = [{"obj=noun.time"}] * n + [{"obj=noun.location"}] * n
    return X, feats, a, b


def test_fit_word_discovers_a_meaning_the_base_lacked():
    X, feats, a, _ = _blobs()
    res = fit_word(X, feats, ["only"], [a], [a], DEFAULT_POLICY)
    assert len(res["keys"]) == 2 and res["events"][0]["kind"] == "split"


def test_base_meanings_merge_only_when_the_data_says_they_are_one():
    rng = np.random.default_rng(1)
    d = 32
    c = unit(rng.normal(size=d))
    X = unit(c + 0.3 * rng.normal(size=(120, d)))
    feats = [{"obj=noun.time"}] * 120
    # two base meanings whose prototypes coincide on one blob of uses -> merged
    p1 = unit(c + 0.05 * rng.normal(size=d))
    p2 = unit(c + 0.05 * rng.normal(size=d))
    res = fit_word(X, feats, ["s1", "s2"], [p1, p2], [p1, p2], DEFAULT_POLICY)
    assert any(e["kind"] == "merge" for e in res["events"])
    assert len(set(res["labels"].tolist())) == 1


def test_base_meanings_stay_apart_when_vectors_separate_them():
    # no readable feature tells them apart, but the vectors do: base meanings keep the benefit of the doubt
    X, _, a, b = _blobs(seed=3)
    feats = [{"obj=noun.time"}] * len(X)
    res = fit_word(X, feats, ["s1", "s2"], [a, b], [a, b], DEFAULT_POLICY)
    assert not any(e["kind"] == "merge" for e in res["events"])
    assert len(set(res["labels"].tolist())) == 2
