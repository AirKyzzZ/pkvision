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
