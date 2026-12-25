# Sarah — an interpretable AI built on English function words

> **Status: Experimental Research Prototype** — Built as a personal learning project to explore interpretable NLP, statistical clustering, and self-editing systems. Not intended for production use.

Sarah starts from the **base of English**, ~350 function words (`of`, `the`, `to`, `in`, `which`, `not`, `because of`, `would`, …) and the sentence structures they create. It reads real text, uses BERT to represent each word in context, groups every word's uses into meanings, writes a human-readable rule and confidence score for each meaning, corrects itself as it reads more, and **can edit every part of itself** against a held-out objective.

This repository is the working system, not just a description of one: the knowledge base it built is committed in [`output/`](output/) and can be inspected, queried, and edited.

## Pipeline (7 steps)

| # | Step | What the code does | Code |
|---|------|--------------------|------|
| 1 | **Start with the base** | 349 function words (prepositions incl. 39 multiword ones, determiners, pronouns, numerals, auxiliaries, modals, conjunctions, wh-words, negation, function adverbs) with **1,297 hand-seeded meanings**, **4,048 example sentences**, and **29 syntactic templates**. Preposition meanings use SNACS labels (Schneider et al., 2018). | [`sarah/base/`](sarah/base/) |
| 2 | **Read lots of text** | ~250k English sentences / 5.7M words (WikiText-2 + Brown, Gutenberg, Reuters, Webtext). Every function-word use becomes a multi-layer BERT vector (`bert-base-uncased`) plus human-readable context features (POS tags, WordNet `lexname` of object/governor, position). | [`corpus.py`](sarah/corpus.py), [`encoder.py`](sarah/encoder.py), [`features.py`](sarah/features.py) |
| 3 | **Group the uses** | Anchored k-means per word initialized from seed prototypes. A meaning is **split** only if cosine silhouette (≥ 0.10), bootstrap ARI stability (≥ 0.55), **and** a two-proportion z-test on a non-lexical feature (z ≥ 3.0, balanced acc ≥ 0.68) all pass. Two meanings are **merged** when they fail that test or exceed 0.80 cosine similarity. | [`senses.py`](sarah/senses.py) |
| 4 | **Learn labels & rules** | Each meaning gets a label, examples, and an ordered **CN2-style decision list** of `IF context THEN meaning` rules scored with conservative Wilson confidence intervals (`z = 1.0`). | [`learn.py`](sarah/learn.py), [`rules.py`](sarah/rules.py) |
| 5 | **Self-correct over rounds** | Reads unseen `stream` sentences round by round. Rules and vectors check each other (updating `alpha`/`beta` evidence), weak rules are revised/deleted, novel uses trigger re-fitting, and global consistency audits are undone if they hurt held-out score. | [`selfcorrect.py`](sarah/selfcorrect.py) |
| 6 | **Self-edit machinery** | Every component is data in one KB and every change goes through a logged `edit()`: policy thresholds, BERT layer weights, centering, and a 256-dim **Fisher LDA adapter**. Edits are kept only if they improve the held-out probe score `(agreement + separation + writing) / 3`. | [`kb.py`](sarah/kb.py), [`meta.py`](sarah/meta.py) |
| 7 | **Read & write** | **Read**: classifies every function word by both vector and rules with explanations (`died --of:Explanation--> cold`). **Write**: fills meaning slots (`He died {cause} cold` → `of`), or attempts to restore missing function words. | [`reader.py`](sarah/reader.py), [`writer.py`](sarah/writer.py) |

### What keeps an AI with no frozen parts from drifting?

Held-out text. Sarah judges every self-edit on unseen sentences it never learns from across three measures: rule/vector agreement, cluster separation, and meaning-guided slot filling. Any edit that lowers the held-out score is rolled back. The judge's own weights live in the KB for human editing, but the AI does not tune its own judge. Human gold data (STREUSLE) serves as a separate external benchmark never seen during learning.

## Results so far (Round 0 KB, prior to self-correction rounds)

Full numbers: [`output/report.md`](output/report.md). Sample outputs: [`output/demo.md`](output/demo.md).

**Human gold meanings (STREUSLE, test split; 31 words, 2,533 uses):**

| Measure | Sarah | Base only | k-means | One cluster/word | Gold MFS | Supervised BERT+kNN (ceiling) |
|---|---|---|---|---|---|---|
| Meaning label accuracy | 0.476 | 0.490 | — | — | 0.378 | 0.710 |
| Grouping B-cubed F1 | **0.514** | 0.510 | 0.462 | 0.373 | — | — |
| Slot filling (gold preps, 2,023 uses) | **0.805** (BERT alone 0.764) | | | | | |

**Held-out unseen sentences (329 words, 6,438 uses):**
- **Meaning-guided slot filling:** **0.600** with Sarah's map vs **0.423** for BERT alone (+17.8 pts).
- **Sentence restoration (`writer.insert`):** F1 **0.235** (weak; see limitations below).

### Honest reading & known limitations

Sarah's unsupervised clustering beats both k-means and the one-cluster-per-word baseline, and its meaning map clearly improves slot filling over BERT alone. However, as an experimental prototype, it has several documented flaws in the committed `output/kb/` state:

- **Noisy cross-word label borrowing:** Coarse context features (e.g., `first`, `self=PRP`) cause unrelated discovered senses to borrow labels like `Expletive` (e.g., labeling `"He"` and `"If"` as `Expletive` in `output/demo.md`).
- **Spurious punctuation/formatting splits:** Some clusters split on quotes, capitalization, or dialogue formatting rather than true semantic differences.
- **Rule coverage gaps:** 41 of 349 words currently have 0 learned rules (including `the`), and high-frequency words like `of` have very few.
- **Round 0 committed state:** The committed KB is still at `round = 0` (`adapter: None`), meaning the self-correction loop and LDA adapter have not yet been applied to it. Reading the corpus has not yet improved STREUSLE label accuracy over the hand-seeded base (`0.476` vs `0.490`).
- **Weak sentence restoration:** Greedy insertion (`writer.insert`) lacks a repetition penalty or global sentence scoring, leading to over-insertion and low F1 (`0.235`).
- **Scope:** This is a specialized study of English function words—it has no general QA, chat, reasoning, or math capabilities.

## Research & methods reused

- **BERT** (Devlin et al., 2019) — contextual vectors (`bert-base-uncased`).
- **Word senses in BERT space** (Coenen et al., 2019) — basis for clustering contextual vectors.
- **Typical-member cluster naming** (Giulianelli et al., ACL 2023) — naming meanings via central examples.
- **SNACS & STREUSLE** (Schneider et al., ACL 2018) — preposition supersense labels and human gold evaluation data.
- **Function-word focus** (Kim et al., *SEM 2019) — motivation for studying closed-class words.
- **Standard statistical & ML tools:** silhouette score (Rousseeuw, 1987), adjusted Rand index, CN2 decision lists (Clark & Niblett, 1989), Wilson score intervals, Fisher LDA, B-cubed F1 (Bagga & Baldwin, 1998), WordNet lexicographer classes, NLTK averaged-perceptron POS tagger, WikiText-2 (Merity et al., 2016).

## Run it

Requires Python 3.10+ (3.12/3.13 recommended for PyTorch compatibility), ~3 GB free disk, ~6 GB RAM (no GPU needed).

```bash
pip install -r requirements.txt
python -m sarah download          # BERT-base (~440 MB) + WikiText-2 + NLTK corpora + STREUSLE
python -m sarah build             # steps 1-4   (~25 min on 4 CPU cores)
python -m sarah learn --rounds 8  # steps 5-6   (~5 min per round)
python -m sarah evaluate          # gold-data & held-out tests -> output/report.md
