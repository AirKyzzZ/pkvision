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
