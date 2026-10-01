# Sarah - run report

## What it knows

- function words in the base at start: 349
- function words active now: 349 (added by the AI: 0, removed by the AI: 0)
- active meanings: 1709 (from the base: 1213, discovered: 496)
- rules: 2415
- self-correction rounds: 0
- edits it made to itself: new_sense 601, name_sense 601, deactivate_sense 189, merge 188, create 1, refit 1
- current encoder layer weights (layers [4, 6, 8, 10, 12]): [0, 0, 1, 1, 1], adapter: None
- checks: rule_agreement=on, revise_rules=on, novelty=on, split_merge=on, label_consistency=on, lexicon_audit=on, structure_audit=on

## Against human gold meanings (STREUSLE, never trained on)

Test half: 31 words with 10+ uses, 2533 uses with gold SNACS labels. (The other half was used to make design choices.)

| measure | value |
|---|---|
| meaning label accuracy - Sarah | 0.476 |
| meaning label accuracy - base meanings only (no reading) | 0.490 |
| meaning label accuracy - Sarah's most common meaning per word | 0.150 |
| meaning label accuracy - gold most-frequent label per word (oracle) | 0.378 |
| meaning label accuracy - supervised BERT+kNN on gold (ceiling) | 0.710 |
| grouping B-cubed F1 - Sarah | 0.514 |
| grouping B-cubed F1 - one cluster per word | 0.373 |
| grouping B-cubed F1 - plain k-means | 0.462 |
| grouping B-cubed F1 - base meanings only | 0.510 |
| writing: given gold meaning, write the preposition - BERT alone | 0.764 |
| writing: given gold meaning, write the preposition - BERT + Sarah's map | 0.805 |

## On unseen test sentences

| measure | value |
|---|---|
| rules and vectors agree | 0.596 |
| separation margin | 0.275 |
| write the word back given its meaning - BERT alone | 0.423 |
| write the word back given its meaning - BERT + map | 0.600 |
| restore removed function words - precision / recall / F1 | 0.197 / 0.293 / 0.235 |

- original: Oil traders said Nigerian Brass River sold for delivery into the U.S.
  - given: `Oil traders said Nigerian Brass River sold delivery U.S .`
  - Sarah wrote: Oil traders have also said that the Nigerian Brass River sold delivery to the U.S.
- original: Would not that be the end of thinking and the end of art??
  - given: `end thinking end art ? ?`
  - Sarah wrote: End thinking end art??
- original: The craft also studied Jupiter's Little Red Spot and the planet's magnetosphere and tenuous ring system.
  - given: `craft studied Jupiter 's Red Spot planet 's magnetosphere tenuous ring system .`
  - Sarah wrote: The craft studied both of the Jupiter 's Red Spot and the planet 's magnetosphere and of its tenuous ring system.
- original: The little man plunged like a rabbit among the tall flowers, the two duellists after him.
  - given: `man plunged rabbit tall flowers , duellists .`
  - Sarah wrote: The man plunged the rabbit into all of them them them all of them all the tall flowers, duellists.

## Score after each round - from a self-correction run that was stopped after round 1

That run started from an earlier version of this knowledge base (before the last refit), so it is not the state above. Its one self-edit (learning an LDA adapter on top of BERT) raised the AI's own held-out score and the external STREUSLE numbers. Data: `output/stopped_run_trajectory.json`.

| round | self-score (probe) | STREUSLE label acc | STREUSLE B-cubed | self-edit kept |
|---|---|---|---|---|
| 0 | 0.503 | 0.484 | 0.517 | - |
| 1 | 0.529 | 0.486 | 0.533 | encoder.adapter: learn a projection from its own meanings (LDA) |

## Some of the edits it made to itself

- r0 **new_sense** `a:new1`: the uses of 'a:classifying' form two groups that a context feature tells apart (gov=verb.stative, accuracy 0.749); silhouette 0.113, stability 0.56
- r0 **new_sense** `about:new1`: the uses of 'about:approximator' form two groups that a context feature tells apart (R1pos=NUM, accuracy 0.709); silhouette 0.273, stability 0.991
- r0 **new_sense** `about:new2`: the uses of 'about:new1' form two groups that a context feature tells apart (govpos=NOUN, accuracy 0.692); silhouette 0.133, stability 0.815
- r0 **merge** `about:new2->about:new1`: centres almost the same (centre similarity 0.816)
- r0 **merge** `about:particle->about:adverb_around`: too few uses to show they differ (centre similarity 0.264)
- r0 **new_sense** `above:new1`: the uses of 'above:higher_rank' form two groups that a context feature tells apart (L1pos=NOUN, accuracy 0.748); silhouette 0.303, stability 1.0
- r0 **new_sense** `according to:new1`: the uses of 'according to:accordance' form two groups that a context feature tells apart (R1pos=DET, accuracy 0.692); silhouette 0.164, stability 0.867
- r0 **new_sense** `according to:new2`: the uses of 'according to:source_info' form two groups that a context feature tells apart (first, accuracy 0.804); silhouette 0.212, stability 0.805
- r0 **new_sense** `according to:new3`: the uses of 'according to:new1' form two groups that a context feature tells apart (R1pos=DET, accuracy 0.73); silhouette 0.161, stability 0.634
- r0 **new_sense** `across:new1`: the uses of 'across:adverb_path' form two groups that a context feature tells apart (R1pos=DET, accuracy 0.849); silhouette 0.325, stability 0.85
- r0 **new_sense** `after:new1`: the uses of 'after:explanation' form two groups that a context feature tells apart (govpos=NOUN, accuracy 0.712); silhouette 0.243, stability 0.778
- r0 **new_sense** `after:new2`: the uses of 'after:subordinator' form two groups that a context feature tells apart (first, accuracy 0.929); silhouette 0.185, stability 0.811
- r0 **new_sense** `after:new3`: the uses of 'after:new1' form two groups that a context feature tells apart (Rclause, accuracy 0.694); silhouette 0.239, stability 0.775
- r0 **new_sense** `after:new4`: the uses of 'after:new2' form two groups that a context feature tells apart (R1pos=DET, accuracy 0.756); silhouette 0.141, stability 0.558
- r0 **merge** `after:repetition->after:pursuit`: too few uses to show they differ (centre similarity 0.173)
- r0 **new_sense** `against:new1`: the uses of 'against:opposition' form two groups that a context feature tells apart (R1pos=PRON, accuracy 0.748); silhouette 0.19, stability 0.987
- r0 **new_sense** `against:new2`: the uses of 'against:comparison' form two groups that a context feature tells apart (R1pos=NUM, accuracy 0.815); silhouette 0.35, stability 0.956
- r0 **new_sense** `against:new3`: the uses of 'against:new2' form two groups that a context feature tells apart (L1pos=PUNCT, accuracy 0.736); silhouette 0.238, stability 0.691
- r0 **merge** `against:background->against:counter_direction`: too few uses to show they differ (centre similarity 0.515)
- r0 **merge** `against:counter_direction->against:protection`: too few uses to show they differ (centre similarity 0.428)
- r0 **new_sense** `ahead of:new1`: the uses of 'ahead of:time' form two groups that a context feature tells apart (R1pos=NOUN, accuracy 0.748); silhouette 0.198, stability 0.844
- r0 **merge** `ahead of:new1->ahead of:time`: no general context feature tells them apart (best None, 0.50) (centre similarity 0.316)
- r0 **new_sense** `all:new1`: the uses of 'all:universal_determiner' form two groups that a context feature tells apart (R1pos=NOUN, accuracy 0.778); silhouette 0.155, stability 0.62
- r0 **new_sense** `along:new1`: the uses of 'along:path' form two groups that a context feature tells apart (objpos=NOUN, accuracy 0.768); silhouette 0.166, stability 0.951
- r0 **new_sense** `along with:new1`: the uses of 'along with:accompaniment' form two groups that a context feature tells apart (obj=pronoun, accuracy 0.839); silhouette 0.24, stability 1.0
- r0 **new_sense** `also:new1`: the uses of 'also:discourse' form two groups that a context feature tells apart (R1pos=VERB_past, accuracy 0.801); silhouette 0.148, stability 0.993
- r0 **new_sense** `also:new2`: the uses of 'also:discourse' form two groups that a context feature tells apart (R1pos=VERB_past, accuracy 0.879); silhouette 0.309, stability 0.865
- r0 **new_sense** `also:new3`: the uses of 'also:new2' form two groups that a context feature tells apart (R1pos=VERB_past, accuracy 0.771); silhouette 0.232, stability 0.963
- r0 **new_sense** `also:new4`: the uses of 'also:new2' form two groups that a context feature tells apart (R2pos=VERB_past+PRON, accuracy 0.737); silhouette 0.189, stability 0.785
- r0 **merge** `also:new4->also:new3`: no general context feature tells them apart (best Rclause, 0.62) (centre similarity 0.373)
- r0 **new_sense** `always:new1`: the uses of 'always:frequency' form two groups that a context feature tells apart (R1pos=VERB_pp, accuracy 0.826); silhouette 0.125, stability 0.598
- r0 **new_sense** `always:new2`: the uses of 'always:new1' form two groups that a context feature tells apart (R1pos=VERB_pp, accuracy 0.798); silhouette 0.195, stability 0.981
- r0 **new_sense** `always:new3`: the uses of 'always:frequency' form two groups that a context feature tells apart (L1pos=PRON, accuracy 0.684); silhouette 0.109, stability 0.683
- r0 **merge** `always:new3->always:frequency`: no general context feature tells them apart (best L1pos=PRON, 0.62) (centre similarity 0.137)
- r0 **new_sense** `am:new1`: the uses of 'am:time_abbreviation' form two groups that a context feature tells apart (L1pos=PRON, accuracy 0.908); silhouette 0.281, stability 0.658
- r0 **new_sense** `am:new2`: the uses of 'am:time_abbreviation' form two groups that a context feature tells apart (last, accuracy 0.958); silhouette 0.46, stability 1.0
- r0 **merge** `amidst:locus->amidst:circumstance`: too few uses to show they differ (centre similarity 0.184)
- r0 **new_sense** `and:new1`: the uses of 'and:narrative' form two groups that a context feature tells apart (Rclause, accuracy 0.69); silhouette 0.225, stability 0.799
- r0 **merge** `and:condition->and:contrast`: too few uses to show they differ (centre similarity 0.418)
- r0 **new_sense** `another:new1`: the uses of 'another:alternative' form two groups that a context feature tells apart (first, accuracy 0.711); silhouette 0.173, stability 0.812
- r0 **new_sense** `another:new2`: the uses of 'another:additional' form two groups that a context feature tells apart (R1pos=NUM, accuracy 0.878); silhouette 0.136, stability 0.59
- r0 **new_sense** `another:new3`: the uses of 'another:new1' form two groups that a context feature tells apart (first, accuracy 0.822); silhouette 0.171, stability 0.733
- r0 **new_sense** `another:new4`: the uses of 'another:new2' form two groups that a context feature tells apart (obj=noun.time, accuracy 0.723); silhouette 0.109, stability 0.696
- r0 **new_sense** `another:new5`: the uses of 'another:new3' form two groups that a context feature tells apart (obj=noun.person, accuracy 0.696); silhouette 0.222, stability 0.798
- r0 **new_sense** `another:new6`: the uses of 'another:new3' form two groups that a context feature tells apart (first, accuracy 1.0); silhouette 0.169, stability 0.562
- r0 **merge** `another:new3->another:alternative`: too few uses to show they differ (centre similarity 0.317)
- r0 **merge** `another:new4->another:alternative`: no general context feature tells them apart (best None, 0.50) (centre similarity 0.129)
- r0 **new_sense** `any:new1`: the uses of 'any:degree' form two groups that a context feature tells apart (objpos=NOUN, accuracy 0.877); silhouette 0.223, stability 0.719
- r0 **new_sense** `any:new2`: the uses of 'any:degree' form two groups that a context feature tells apart (objpos=NOUN, accuracy 0.877); silhouette 0.25, stability 0.62
- r0 **merge** `any:new2->any:existential`: no general context feature tells them apart (best govpos=VERB_pres, 0.61) (centre similarity 0.394)
- r0 **new_sense** `anybody:new1`: the uses of 'anybody:free_choice' form two groups that a context feature tells apart (L1pos=ADP, accuracy 0.884); silhouette 0.176, stability 0.95
- r0 **new_sense** `anything:new1`: the uses of 'anything:existential' form two groups that a context feature tells apart (govpos=VERB_base, accuracy 0.693); silhouette 0.106, stability 0.688
- r0 **new_sense** `are:new1`: the uses of 'are:existential' form two groups that a context feature tells apart (govpos=NOUN, accuracy 0.715); silhouette 0.124, stability 0.821
- r0 **new_sense** `are:new2`: the uses of 'are:progressive' form two groups that a context feature tells apart (govpos=NOUN, accuracy 0.851); silhouette 0.242, stability 0.774
- r0 **new_sense** `are:new3`: the uses of 'are:new1' form two groups that a context feature tells apart (objpos=NOUN, accuracy 0.695); silhouette 0.114, stability 0.747
- r0 **new_sense** `are:new4`: the uses of 'are:new2' form two groups that a context feature tells apart (L1pos=PRON, accuracy 0.7); silhouette 0.283, stability 0.844
- r0 **new_sense** `are:new5`: the uses of 'are:new3' form two groups that a context feature tells apart (R1pos=PRON, accuracy 0.804); silhouette 0.233, stability 0.79
- r0 **merge** `are:new2->are:new4`: no general context feature tells them apart (best None, 0.50) (centre similarity 0.139)
- r0 **new_sense** `around:new1`: the uses of 'around:approximator' form two groups that a context feature tells apart (R1pos=NUM, accuracy 0.741); silhouette 0.393, stability 1.0
- r0 **merge** `around:nearby->around:adverb_present`: too few uses to show they differ (centre similarity 0.32)

Full list: `output/changelog.md`.
