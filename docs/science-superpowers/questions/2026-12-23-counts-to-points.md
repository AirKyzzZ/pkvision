# Do right counts give the right points?

**Question.** On the fresh test clips, does knowing the number of flips and twists give the starting points of the FIG 2026 table as well as knowing the name does?

**Why.** The paper says that counting is not scoring. So far that rests on the table alone, not on clips.

**Clips.** Test clips with a usable count (57) whose true name has a FIG 2026 row by the links of `2026-12-23-name-to-points.md`. The number is not known yet.

**Truth.** The value of the row of the true name.

**Guesses compared.** For counts: the middle value of all table entries with the same flips and twists, on our annotated table. If no entry has them, the middle value of the whole table.

1. True counts: the best a perfect counter could do.
2. True counts and direction.
3. The counts read by `final`.
4. The name read by `final`, through its row. No row counts as wrong; its error is that of the middle value of the whole table.
5. The middle value of the whole table, for everyone.

**Measures.** Same points (within 0.05) and mean error in points. Main comparison: 4 against 1, sign test on the size of the error, two-sided.

**Predictions, before any of this was computed.** Same points: 15% for true counts, 20% with direction, 75% for the name. Mean error: 0.55, 0.50 and 0.20. The name wins, p < 0.05.

**Limits.** Exploratory. The name has an advantage: an exact name shares the link of the truth, right or wrong. Links and counts come from Claude agents. The flips and twists of the table are our annotation, with the cork convention still open.

## Results (2026-12-23)

40 clips have both a usable count and a row.

| Guess | Same points | Mean error in points |
|---|---|---|
| True counts | 3 of 40 (8%, 3 to 20%) | 0.90 |
| True counts and direction | 2 | 0.92 |
| Counts read by `final` | 2 | 0.96 |
| **Name read by `final`** | **32 (80%, 65 to 90%)** | **0.28** |
| Middle value of the table | 0 | 1.57 |

- **A perfect counter would not give the points.** The name is closer than the true counts on 36 clips and further on 4 (p < 0.001).
- **Counts do carry something:** 0.90 points off against 1.57 for a constant.
- **Part of the gap is built in.** An exact name shares the link of the truth. On the 13 clips where the name is wrong, it is closer on 9 and further on 4 (p = 0.27): not shown.
- **Why counts fail:** clips with one flip and one twist are worth from 1.9 to 5.5 points.
- Predictions: 15, 20 and 75% for the same points; 0.55, 0.50 and 0.20 for the error. Counts did worse than I expected.

**Two checks added after the result.** The guesses used the values of the 2025 table and the truth those of 2026. With 2026 values joined by name, true counts give 4 of 40 and an error of 0.86. If the best value for each pair of counts is picked from the answers themselves, which no real method could do, counts reach 19 of 40 and 0.55.
