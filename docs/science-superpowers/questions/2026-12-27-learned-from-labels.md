# Does a small model trained on our labels help to name tricks?

**Question.** Can a classifier on top of a frozen video model, trained on the tricks that the author has labelled, name tricks in new runs, and does it correct the language model where its readers disagree?

**Why.** Four more readings of the same pictures did not correct the doubtful names, and new readers repeat the first mistakes. A model that learns from labels can fail in other ways. It is also the baseline that a reader of the paper will ask for: we say that a classifier fits this sport badly, and we never measured one on whole runs.

**Data.** 561 tricks of 93 runs labelled by the author: 231 from runs marked without a list, 330 from lists that the author checked. 505 have a row of the French table, 84 rows, many with one or two examples. As further examples, the catalogue clips of Parkour Theory whose name gives a row, without the clips kept for blind tests.

**Method.** The athlete is followed as in the second look, in one tight and one wide crop. A video model, V-JEPA 2 ViT-L, turns each crop into numbers and is not trained further. We compare its general version and the one trained on the dives of Diving48. On top, a linear classifier. Settings are chosen inside the training runs only. A run is never used to name itself, and neither are other runs of the same athlete.

**Tests, on the 31 runs marked without a list.**
1. *Alone.* The share of the judge's tricks with a row that it names right, given the time of the trick. Beside it: the commonest name, and the language model on the same tricks.
2. *Together (main test).* On the 61 doubtful tricks with a row, it chooses among the rows proposed by the readers. The lists have 37 right.

**Prediction.** Alone, 40%. Together, 39 of 61: not enough.

**Rule, fixed now.** At least 42 of 61, and a two-sided sign test under 0.05 against the lists, and it is tested on new runs. Otherwise the language model stays alone, and the result goes into the paper as the baseline. One final setting is scored; anything tried after that is called exploratory.

**Known limits.** The author labelled 330 of the training tricks with the list in view. The time of a trick comes from the readers. We know the results of these runs for the language model, not for this one.

**Set before any result.** Both versions receive 32 frames, from 0.25 s before the trick to 0.2 s after. They share one encoder, which we checked: only the last layer of the Diving48 version was trained on dives, so for that version we use the output of this layer, and for the general one the averages and maxima of the encoder. The chosen settings are the version, the crop, the use of the catalogue clips and the strength of the penalty.

## Result

**Alone it names 31% right (58 of 190 tricks, 24 to 37), together 33 of 61 against 37 for the lists. The rule asked for 42, so it is dropped as a helper and kept as a baseline.** We had predicted 40% and 39.

- **Beside it.** The commonest name gives 12% (23 of 190). The right name is among its first three on 47%. On the 174 tricks that the language model also found, that model has 138 right (79%) and the classifier 56 (32%).
- **Together.** Choosing among the rows proposed by the readers, it corrects 11 names and breaks 15 (p = 0.56).
- **Settings.** In 27 of 28 groups of athletes the inner choice was the general encoder, the tight crop, no catalogue clips and the smallest penalty of our list.
- **Pictures.** Of the first 40 crops of runs, 37 follow the athlete through the trick; two lose them and one follows a bystander. All were kept.

**Exploratory, after the result.**
- Smaller penalties change little: 58 to 61 of 190 for the general encoder, 52 to 63 for the layer trained on dives.
- More labels help and the gain has not stopped: 12% with an eighth of the athletes, 17% with a quarter, 25% with half, 28% with three quarters, 32% with all. The share is an average over five draws, with one fixed setting.
- It has 0 of 31 names with fewer than 5 examples, 17 of 77 with 5 to 14, and 44 of 82 with 15 or more.
- Where it gives the same name as the list, the list is right on 52 of 58; elsewhere on 86 of 116. This may help to choose what to check first. It was found afterwards and needs new runs.

**Mistakes on the way.** The first version of the script threw away the only layer that was trained on dives, so the two versions gave identical numbers. We saw this on the catalogue clips, before any score. An undefined motion value in the tracker was corrected before the runs were cropped, and the catalogue clips were cropped again.
