# Do raises bring the list closer to the official French marks?

Written before any raise was given, and before any list of the fifteen new runs (y1 to y15) was opened. The ten runs of 2025 (x1 to x10) are open: their lists are 4.97 too low on average.

**Why.** Our score takes the value of each trick in its simplest form. The French rules raise a trick for its landing, take-off, distance, shape and links, and allow one trick to count twice when the second is a clear variation. On the author's own marks, rules for raises never helped (0.071 a trick for no raise, 0.074 and 0.079 for two rules). There raises are rare: 27 of 170 tricks, about 0.08 a trick. The official totals leave room for about 0.7 a trick.

**Method.** One agent per run describes how each trick was done, from the pictures: place, height, distance, shape, links, faults. Then three agents, without video, give each trick its points from these facts, the grid and the sizes taught to judges (a private note). They are not told that the lists are too low. We take the middle of the three. The five best different tricks count, and in a second version one repeat also counts if two of three call it a clear variation.

**Fixed before** (sha256): builder f2b18b359a280b8e, scorer 59a76d245b33313f, private note 07f96eb52237ccda, grid 064ef68187101190.

**Measures.** Distance to the official difficulty, on the ten runs and on the fifteen new runs apart. The fifteen decide.
1. Raises and one repeat, against the list as it is.
2. Control: the average raise added to every run alike. Since the list is too low, any raise helps. Raises tell something about a run only if they beat this.

**It holds if** on the fifteen runs measure 1 is closer than the list with p < 0.05 (sign flips, one side). **Raises are informative if** they also beat the control with p < 0.05.

**Predictions.** Raises and one repeat add about 1.8 to a run. On the fifteen runs the distance goes from 5.3 to 4.0 and measure 1 holds. The control is as good (4.0), so not informative. The author's sizes are too small to close the gap.

**Known limits.** The writer knows the official marks of all runs. The note on sizes comes from a training of October 2026, after all these events. The marks of 2025 follow an older table of raises, up to 3 points for a landing.

## Result

Run and scored on 25 December 2026 with the files named above. 25 agents described 144 tricks, 15 gave points. The three judges of a group are 0.09 points apart on a trick.

**It does not hold, and the raises are not informative.**

| Fifteen runs, points off the official difficulty | Predicted | Found |
| --- | --- | --- |
| List as it is | 5.3 | 4.21 |
| Raises and one repeat | 4.0 | 3.86, p = 0.127, closer on 9, further on 3 |
| Control: the same average for every run | 4.0 | 3.82, p = 0.569 for raises against it |
| Average of the other runs | 3.66 | 3.66 |

- Raises and one repeat add 0.69 to a run, not the 1.8 predicted. On the ten runs of 2025 they add 0.43 and give 4.54 against 4.97 for the list (p = 0.003), but again no more than the control (4.54).
- The agents raise by 0.08 a trick on average, lowered tricks included. The author also raises by about 0.08. So raises of the size taught to judges cannot fill the gap to the official marks.
- Three repeats were called a clear variation: a B-twist, a gaet pimp and a raiz.

**What is left** as a cause of the gap: tricks that the readers miss or name too low, or panels that give more than the grid. Totals alone cannot tell these apart. A judge who marks some of these runs without our list can.
