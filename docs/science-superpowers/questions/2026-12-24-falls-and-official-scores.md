# Do falls explain the gap to the official difficulty?

Written before the readers start (script sha256 fbb27148c87d061c).

**Why.** On 32 runs of the 2022 Worlds, a line on the three best tricks of the list is 1.13 off the official difficulty. The two largest misses that I looked at, q3 and t2, both have a hard double that lands badly. The list kept both tricks.

**Method.** One Opus 5.6 reader for each run looks only at the landings of the six best tricks of the list (177 tricks). It gets no name, no value and no score. It says which part of the body touches first, which part takes the impact, what the hands do, the lowest part after, and the time until the athlete goes on.

**Rules compared, fixed now.** The three best tricks are taken again after dropping:

- R0. nothing (1.13);
- R1. tricks where the body slammed or another part landed first;
- R2. R1, and tricks where the feet took the impact and the athlete then fell;
- R3. R2, and tricks where the hands carry weight and more than one second passes before going on.

The line is fitted again without each run, women and men apart, as before. If tricks are dropped, the next best ones of the list take their place.

**Caution.** I know the official scores of q3 and t2, and R2 and R3 were written with q3 in mind. So this is development. The French code keeps a trick that ends in a fall after the feet, so only R1 can apply there.

**Predictions.** R1 finds t2 and at most three other tricks: 1.05. R2 drops 8 to 15 tricks: 0.98. R3 is no better than R2. The gain of R2 over R0 has an interval that includes zero.

## Result

| Rule | Tricks dropped, of 177 | Off by | Gain over R0 (95% interval) |
|---|---|---|---|
| R0, nothing | 0 | 1.13 | |
| R1, body slammed or landed first | 1 | 1.13 | 0.00 |
| R2, and fell after the feet | 22 | 1.10 | 0.03 (-0.26 to 0.37) |
| R3, and hands with weight for over a second | 26 | 1.19 | -0.06 (-0.36 to 0.29) |
| After the fact: seat or back on the ground | 7 | 1.08 | 0.05 (-0.01 to 0.14) |

**No. Falls do not explain the gap.** The predictions were 1.05 for R1 and 0.98 for R2, with 8 to 15 tricks dropped. R1 finds only the crash of t2. The list had read it as a single back flip, too low to be one of the three best, so nothing moves. R2 repairs q3 (3.9 off to 0.1) and makes other runs worse by as much.

Two things are learned. Falling forward on the hands after the feet is common, and the official panel does not seem to drop those tricks as a rule. And 21 landings of 177 are hidden or unclear, about one in eight, so a rule on landings cannot be sure from this one camera.
