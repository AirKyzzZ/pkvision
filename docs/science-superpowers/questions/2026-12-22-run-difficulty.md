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

## Dev results and what is fixed before the test (2026-12-22)

| 10 dev runs | Spearman | Mean error | Bias |
|---|---|---|---|
| D, `three` | 0.81 | 3.10 | +3.00 |
| D, constant answer | | 3.40 | |
| E, `three` | 0.81 | 1.10 | +0.40 |
| E, constant answer | | 1.86 | |

- **The order is right, the scale is not.** On the six runs the panel put at 10.5 or more, the AI is 0.5 below to 2.5 above. On the four it put at 5 or less, the AI is 5 to 6 points too high.
- **Why:** the code gives placement and variety points for "a trick", without saying how hard. The AI pays them for flips worth 0 in the table; the panel clearly did not.
- **The AI judges agree with each other** more than people do: 0.23 apart on D, against 0.46 for two human judges.

**Fixed now, nothing changes in what the judges are asked.** The primary analysis stays as written above. Two corrections, computed from the same judgments, are reported beside it:

1. `line`: D = -12.84 + 1.894 x (D of `three`), kept between 0 and 15. Leave-one-out error on dev: 1.68.
2. `strict`: for each judge, only landed tricks worth at least 1 in the table are hard. D = trick box + number of thirds of the run (from first step to end) that hold a hard trick + time points x min(1, hard tricks / 3) + 0.5 x hard tricks, at most 3 + technique. Then the middle of the three judges. Error on dev: 1.33, chosen among three thresholds (0.5, 1, 1.5), so flattering.

**Predictions on test, revised after dev:** Spearman of `three` 0.75. Its raw error 2.8 will not clearly beat the constant. `strict` 1.8, `line` 1.9, constant 2.9.

## Test results (2026-12-22, 22 runs, read once)

| D on 22 test runs | Spearman (95%) | Mean error | Bias | Against the constant |
|---|---|---|---|---|
| `three`, raw (primary) | **0.86** (0.62 to 0.95) | **3.30** | +3.30 | closer on 7, further on 12, 3 ties, p = 0.36 |
| `line`, fixed on dev | 0.86 | **1.37** (0.99 to 1.77) | +0.51 | closer on 18, further on 4, p = 0.004 |
| `strict`, fixed on dev | 0.84 (0.59 to 0.95) | 2.02 | +1.62 | closer on 12, further on 8, 2 ties, p = 0.50 |
| Constant answer | | 2.55 | | |

E, secondary: Spearman 0.88 (0.71 to 0.96), error 1.34 against 1.89 for the constant, closer on 15 and further on 7 (p = 0.13).

**Reading.**

- **It ranks runs in nearly the panel's order.** This is above the prediction (0.75).
- **Its raw points are wrong, and H0 is not rejected.** The raw score is 3.3 points too high, further from the panel than the constant answer. It adds 5.0 points on the seven runs the panel put at 5 or less, 2.1 on the eleven at 9 or more.
- **A straight line learned on ten runs corrects most of it.** 1.37 points of error, about the same at every level. This was a secondary analysis, fixed before the test.
- **The rule we wrote ourselves to explain the gap, `strict`, did not hold:** 1.33 on dev, 2.02 on test.
- **It is not a human judge.** One human judge is 0.23 from the official D, so the corrected AI is about six times further. **Corrected on 2026-12-23:** the official score is the middle mark of the same three judges, so 0.23 is half the gap between two judges by construction. Against the mean of the two others, one judge is 0.42 away (0.34 to 0.50, 47 men), and the corrected AI is about three times further.
- Two AI judges are 0.30 apart on D and 0.62 on E. They agree with each other far more than with the panel, so asking more of them would not fix the bias.

**Predictions against results:** Spearman 0.75, got 0.86. Raw error 2.8, got 3.30. `strict` 1.8, got 2.02. `line` 1.9, got 1.37. Constant 2.9, got 2.55. E Spearman 0.45, got 0.88.

**Checks made after the scores were opened (exploratory).**

- Simple measures do worse on D: run length 0.19, number of tricks 0.43, number of flips 0.44. The value of the hardest trick alone, as read by the AI, gives 0.73.
- Each judge alone: 0.84, 0.85, 0.87. Three are barely better than one.
- Men only (16): 0.90. Women only (6): 0.59 with an interval from -0.95 to 1.00 on D, -0.22 on E. Nothing can be said about women's runs.

**What went wrong in the test conditions.**

- **The venue screen was not covered.** On 18 of 22 runs a judge reported a readable board: names, a clock and other athletes' totals. They were told not to use it. In the six second runs where I looked at the screen area, one picture every four seconds, the athlete's own total did not appear, and no judge reported seeing one. The four other second runs were not checked. The names mean that memory of the published results cannot be excluded.
- **Judges shared a folder and overwrote each other's pictures.** Twelve of the 66 reported opening pictures of another run, noticed it and set them aside. Without those twelve the Spearman is still 0.86 and the error of `line` is 1.30.
- **Next time:** mask the venue screen, one folder per judge, and runs filmed after the model's training.
