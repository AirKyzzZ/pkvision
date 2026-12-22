# Can Opus 5.6 give a whole run the difficulty score the judges gave? (2026-12-22)

**Status: dev part exploratory, test part confirmatory.** Committed before any run is judged.

**Why:** the paper is about a judge, and until now nothing in it gives points. The official results of the 2022 World Championships in Tokyo publish the difficulty score (D, out of 15) and the execution score (E, out of 15) of each run, and the videos are public.

**Runs:** 46 qualification runs fetched on 2026-12-22 from the federation's channel, none of the 14 fetched before, so the sealed blind clips are not touched. 14 are marked DNF and left out. The 32 scored ones get neutral names. Drawn with seed 20261222, stratified on men and women: **10 dev, 22 test** (16 men, 6 women). The score is read from the graphic in each video by one agent, twice, and is the same as the published result on all 32.

**What the judge sees:** the run without its last 27 seconds, where the score appears, and with the name bar covered. A scoreboard in the venue can show other athletes' totals; the judge is told not to use it. A run is judged alone, by an agent that sees no other run and is told only whether it is a men's or a women's run, because the tables differ.

**What it does:** lists the tricks with frames, then fills the boxes of the 2022 code one by one (Trick 5, Run 5, Variety 5, then execution) from a rulebook written from the official documents. No typical score is given. Two gaps are filled by choice: the time and connection lists of 2022 were not found, so the April 2023 lists stand in, and the size of the place adjustment is left to the judge.

**Strategies:** `one`, a single judge; `three`, the middle of three independent judges, the way the federation combines its own.

**To beat:** the constant answer, the mean official D of the dev runs. **Human yardstick:** among 47 men, one judge is 0.23 from the official D on average, and two judges are 0.46 apart. The official score is the middle of the three, which makes the first figure a little low.

**Test, read once, primary:** Spearman correlation between the D of `three` and the official D on the 22 runs, with a 95% bootstrap interval, and the mean absolute error against the constant answer (paired sign test on the runs). A straight-line correction fitted on dev is reported apart. E is secondary.

**Predictions on test:** Spearman 0.70 for D, mean absolute error 1.6 points for `three` against 2.5 for the constant; E: Spearman 0.45. H0: the judge's error is not smaller than the constant's.

**Known limits, before the run:** one competition, one camera, 2022 rules, part of the D score is opinion (technique, placement adjustments). The model may have seen these public videos or results in training; names are covered, but this cannot be excluded.

Credit: FIG, World Gymnastics Channel.
