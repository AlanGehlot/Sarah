# Sarah — an AI built on the base of English function words

Sarah starts from the **absolute base of English**, the ~350 function words (`of`, `the`, `to`, `in`,
`which`, `not`, `because of`, `would`, …) and the sentence structures they create. It reads real text,
uses an LLM (BERT) to see each word in context, groups every word's uses into meanings, writes a
rule and a confidence score for each meaning, corrects itself as it reads more, and **can edit every
part of itself**. Then it uses what it built to read and write.

This repository is the working system, not a description of one: the knowledge it built is in
[`output/`](output/) and can be inspected, queried and changed.

## The plan, step by step, and where each step lives

| # | Plan | What the code does | Code |
|---|------|--------------------|------|
| 1 | **Start with the base** | 349 function words in 5 groups (prepositions incl. 39 multiword ones, determiners, pronouns, numerals, auxiliaries, modals, conjunctions, wh-words, negation, function adverbs) with **1,297 first-guess meanings** and 4,048 example sentences; 29 sentence structures (PREP + noun phrase, MODAL + base verb, SUBORDINATOR + clause, …). Preposition meanings use the SNACS labels from Schneider et al. (2018). | [`sarah/base/`](sarah/base/) |
| 2 | **Read lots of text** | ~250k English sentences / 5.7M words: a slice of English Wikipedia (WikiText-2) plus Brown, Gutenberg, Reuters and web text. Every function-word use becomes a BERT vector (several layers kept) plus readable context features (part of speech around it, WordNet class of the noun after it and the word it attaches to, position). | [`corpus.py`](sarah/corpus.py), [`encoder.py`](sarah/encoder.py), [`features.py`](sarah/features.py) |
| 3 | **Group the uses** | Per word, the base meanings are the starting centres; the data moves them. A meaning is **split** when its uses form two groups that are separated in vector space, stable under resampling, **and** told apart by a general readable feature. Two meanings are **merged** when they fail that same test. | [`senses.py`](sarah/senses.py) |
| 4 | **Build its own understanding** | Each meaning gets a label, a name, example sentences and **IF-context-THEN-meaning rules** (a decision list) with confidence scores. New meanings borrow a label from a base meaning they resemble or from how that label behaves across all other words. | [`learn.py`](sarah/learn.py), [`rules.py`](sarah/rules.py) |
| 5 | **Self-correct over time** | Round by round it reads sentences it has never seen. Rules and vectors are checked against each other: agreement raises confidence, contradiction lowers it; weak rules are re-learned or deleted; uses that fit nothing pile up until the word is re-fitted (new meanings, merges); meanings are relabelled when they behave like another label across words; words are added to or removed from the base; categories are fixed to match the structures actually formed. | [`selfcorrect.py`](sarah/selfcorrect.py) |
| 6 | **Nothing is frozen** | Everything is data in one knowledge base and every change goes through one logged `edit()`: the base words and meanings, structures, meanings, rules, confidences, centroid vectors, which BERT layers it listens to, a learned adapter (its own weights), the policy numbers that decide how it splits/merges/trusts, and which self-checks are switched on. The AI tries edits to its own machinery and keeps them only if it then fits **unseen text** better; checks whose edits keep hurting get switched off by the AI itself. | [`kb.py`](sarah/kb.py), [`meta.py`](sarah/meta.py) |
| 7 | **Use it** | **Read**: every function word gets a meaning from its vector and from its rules, with an explanation and the structure it builds (`died --of:Explanation--> cold`). **Write**: fill a slot with the word that expresses a requested meaning (`He died {cause} cold` → `of`), or put back the function words a bare sentence needs. Reading with `--learn` keeps refining it. | [`reader.py`](sarah/reader.py), [`writer.py`](sarah/writer.py) |

### What keeps an AI with no frozen parts from drifting?

The text. Sarah judges every edit to itself on held-out sentences it never learns from, by three
measures: its readable rules and its vectors agree, unseen uses sit clearly inside one meaning,
and, told only a meaning, it can write the right function word back. An edit that makes it fit
unseen real text worse is undone. The judge's weights are also in the knowledge base (a person can
change them), but the AI does not tune its own judge, because then nothing would anchor it.
A second, external check that the AI never sees during learning is human gold data (below).

## Research it reuses

The earlier search found the pieces exist separately, and this project combines them:

- **BERT** (Devlin et al., 2019): the LLM giving context vectors; original `bert-base-uncased` weights.
- **Word senses form clusters in BERT space** (Coenen et al., 2019, Google, *Visualizing and Measuring
  the Geometry of BERT*): the reason step 3 works at all.
- **Naming clusters by their most typical member** (Giulianelli et al., ACL 2023): Sarah names each
  meaning by its most central example sentences plus a label; no text generator was available offline,
  so labels come from the base or from other words instead of generated definitions.
- **SNACS preposition supersenses and the STREUSLE corpus** (Schneider et al., ACL 2018): labels for the
  preposition base, and human gold data for testing.
- **BERT + k-nearest-neighbours for preposition senses** (the preposition-sense work from the earlier
  search): used as a *supervised ceiling* in the evaluation.
- **Unsupervised clustering often does not beat one-cluster-per-word** (the 2025 study from the earlier
  search): the evaluation reports that baseline, and step 3's "readable feature must confirm the split"
  rule is the answer to it.
- **Function words are central but understudied** (Kim et al., *SEM 2019): motivation.
- Standard tools: silhouette (Rousseeuw 1987), adjusted Rand index for stability, decision lists
  (Rivest 1987; CN2, Clark & Niblett 1989), Wilson score intervals for confidence, Fisher LDA for the
  learned adapter, B-cubed F1 (Bagga & Baldwin 1998), WordNet lexicographer classes, the NLTK
  averaged-perceptron POS tagger, WikiText-2 (Merity et al., 2016).

## Results so far (knowledge base after the first reading, before self-correction rounds)

Full numbers: [`output/report.md`](output/report.md). Readings and question examples: [`output/demo.md`](output/demo.md).

Human gold meanings (STREUSLE, test half; the other half was used for design choices):

| measure | Sarah | base only | k-means | one cluster/word | gold most-frequent label | supervised BERT+kNN |
|---|---|---|---|---|---|---|
| meaning label accuracy | 0.476 | 0.490 | - | - | 0.378 | 0.710 |
| grouping B-cubed F1 | **0.514** | 0.510 | 0.462 | 0.373 | - | - |
| given the meaning, write the preposition | **0.805** (BERT alone 0.764) | | | | | |

Unseen test sentences (329 words, 6,438 uses): given a use's meaning, writing the right word back:
0.600 with Sarah's map vs 0.423 for BERT alone. Restoring removed function words is weak
(F1 0.235) because the insertion threshold is not tuned yet and it over-inserts.

Honest reading of these numbers: Sarah's grouping of uses beats every unsupervised baseline,
including the one-cluster-per-word baseline that a 2025 study found hard to beat, and its meaning
map makes writing clearly better than BERT alone. Its meaning labels are not yet better than the
base meanings on their own (reading the corpus has not added label accuracy), and they stay far
below a supervised classifier trained on the gold labels.


## Run it

Needs Python 3.10+, ~3 GB free disk, ~6 GB RAM, no GPU.

```bash
pip install -r requirements.txt
python -m sarah download          # BERT-base (~440 MB) + a slice of Wikipedia + NLTK corpora + STREUSLE
python -m sarah build             # steps 1-4   (~25 min on 4 CPU cores)
python -m sarah learn --rounds 8  # steps 5-6   (~5 min per round)
python -m sarah evaluate          # gold-data and held-out tests -> output/report.md
```

The knowledge already built is committed in `output/kb/`, so after `download` you can go straight to:

```bash
python -m sarah read "He died of cold in the night because he had no coat."
python -m sarah write "He died {cause} cold {time} the night." --explain
python -m sarah write "man died cold night"
python -m sarah read --learn "Some new sentence it should learn from."
python -m sarah edit policy.merge_similarity 0.9 --reason "I think it merges too eagerly"
python -m sarah refit             # re-form meanings from memory after an edit
```

Meaning labels you can ask for when writing include `cause`, `time`, `place`, `goal`, `source`,
`purpose`, `owner`, `part`, `topic`, `instrument`, `company`, `contrast`, `condition`, `concession`,
`future`, `ability`, `permission`, `obligation`, `possibility`, or any label in the meaning map.

## Files

- `output/meaning_map.md`: every word, its meanings (label, name, confidence, support, examples) and rules.
- `output/changelog.md`: every edit the AI made to itself, with the reason.
- `output/report.md` / `output/results.json`: measurements.
- `output/kb/`: the knowledge base itself (`kb.json` + `vectors.npz` + `changelog.jsonl`).
- `tests/`: `python -m pytest -q tests`.
