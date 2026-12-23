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
