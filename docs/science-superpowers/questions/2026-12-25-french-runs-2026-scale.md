# Do the lists follow the official French marks on three more events?

Written before any reader has seen these runs. The official marks were known to the person who wrote this, not to the readers.

**Why.** On ten runs of the 2025 championships the list was 4.97 off the official difficulty and always too low (`2026-12-25-french-championship-runs.md`). Two questions stay open: does a fixed correction learned there hold on other events, and does the composition line hold on the scale of 9 points that is in use since December 2025?

**Runs.** Fifteen men's runs, y1 to y15, by eleven athletes of 18 or older: six from the championships of June 2026, six from an event of March 2026 and three from December 2025. The names were given by the author, who watched the clips and knows the athletes, and matched to the official results. 29 clips were found. Left out: four under 18, three that the author did not recognise, three clips of one athlete with one mark, two clips that hold two athletes, one with a hidden cut, one of 17 seconds. The names stay out of this repository.

**Known limits.** Some athletes appear at two events, and four also appear in the ten earlier runs. The author did not mark these runs and was not on the panel of any of the three events (said on 25 December, before the scoring). The video may be cut close to the first trick. We assume that the one published mark belongs to the run in the video. The clips are shorter than most earlier ones and the marks lie close together, so the average is a strong rival: 3.66 off for difficulty, 0.54 for composition.

**Readers.** Same as for x1 to x10.

**Measures** (scorer sha256 db3014e4452dfce1, official marks 775dd48fdfad45f2).
1. Rank correlation between the five best tricks and the official difficulty, with a permutation test on one side.
2. The sum of the five best tricks plus 3.45, the middle of the ten gaps of 2025, against the average of the fourteen other runs.
3. The sum as it is.
4. Composition: the line fitted on the runs that the author marked (0.145 for each point of difficulty, minus 0.52), rounded to a quarter, against the average.

**It holds if** the rank correlation has p < 0.05 and measure 2 comes closer than the average.

**Predictions.** Rank correlation 0.55. With the correction 3.8 off, so not closer than the average. As it is, 5.3 off and 4.5 too low. Composition 0.9 off, not closer than the average.

## Result

Read and scored on 25 December 2026 with the scorer and marks named above. The readers were stopped once for lack of memory, after 25 of 45 readings, and restarted later the same day with these kept. 81 readings and settlings in all.

**It does not hold.** The order agrees with the official one, but the corrected list is not closer than the average.

| Measure | Predicted | Found |
| --- | --- | --- |
| Rank correlation | 0.55 | 0.46, p = 0.043 |
| List + 3.45, points off (average 3.66) | 3.8 | 3.88, closer on 9 of 15 |
| List as it is, points off | 5.3 | 4.21, closer on 8 of 15 |
| List as it is, signed | -4.5 | -2.73 |
| Composition, points off (average 0.54) | 0.9 | 1.03, closer on 4 of 15 |

- The correction learned on 2025 does not travel: the gap is -5.35 on the six runs of March 2026, -0.78 on the six of June and -1.40 on the three of December.
- **Composition fails.** The line fitted on the author's marks gives 0.90 too much on average and does not order the runs (rank correlation 0.04). The official marks lie between 1.5 and 4 out of 9. The earlier success, 0.67 against 1.11 on six runs, was on the marks of the author, on whose marks the line was fitted.

**After opening (exploratory).** Two runs, y2 and y7, have fewer than five listed tricks and are 10.2 and 12.3 too low. The clip of y7 lasts 19 seconds and ends with a cut, so the run may go on after it. Without these two the list is 3.13 off, against 4.14 for the average. This choice was made after seeing the marks and proves nothing. Over all 25 French runs the list is 4.51 off against 4.69 for the average, 3.63 too low, closer on 14, with a rank correlation of 0.67.
