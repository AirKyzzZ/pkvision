# Does the rebuilt body tell a back flip from a side flip?

Written while the bodies of runs s1 to u4 are being computed. None of them has been seen.

**Why.** Several of the reader's wrong names swap a side flip and a back flip. The camera often looks along the direction of travel, and then the two look alike in pictures.

**The measure.** No training and no camera is needed. From the last frame where the trunk leans less than 35 degrees to the first where it passes 95, the turn of the trunk is split in two parts: around the line between the hips (forward or backward) and around the line from back to chest (sideways). Only the sign of the first part is used: positive means backward.

**Where it comes from.** It was built on the Amsterdam runs (v1 to v8). First, the check of question `2026-12-24-body-for-names.md`: the drawn body follows the athlete on 41 of the 47 tricks. It loses the athlete on 4 (v4n1, v4n3, v5n1, v6n2) and is partly wrong on 2. My prediction was fewer than 35, too low. Then the sign agreed with the judge on 24 of 25 tricks that have less than a full twist. The other one is v8n6, a side flip for the judge, a back flip for the reader and for the body.

**The test.** Tricks of s1 to u4 with less than a full twist by the judge's name.

- Backward: back flip, wall flip, gainer, swing gainer, giant, castaway, Gaet pimp, palm flip, macaco, and their doubles.
- Forward or sideways: side flip, front flip, webster, aerial, A-twist, inward side, loser side flip, tunnel side flip, palm side flip, raiden, kroc touchdown, front handspring, and swing versions of these.
- Out: names with one twist or more, wall spin, palm spin, raiz, cheat gainer, moves that are not flips, tricks where the trunk never passes 95 degrees, and tricks where the crop has lost the athlete. The last are marked from the pictures before the sign is printed.

**Predictions.** The sign agrees with the judge on at least 85% of the tricks that can be measured. The reader's own names give the right side on about 93%, so the body alone does not beat it. Where the two disagree, the body is right at least half of the time.

**Fixed before any sign was printed** (24 December, 13:41). The list holds 45 tricks: 21 backward, 24 forward or sideways. The double side flips count as sideways and the wall inward front as forward. In runs s1 to t1 the crop has lost the athlete on s1n8, s2n4, s4n4 and t1n1 to t1n4, marked from pictures and drawn bodies, without the sign. The script asks for the same marks on the other runs before it prints anything. Its sha256 is 70bded74a93e629eda8e0f78d3bb7107ee4eef9293d039aa09c94e376266619c.

## Result

| 45 tricks, 8 lost by the crop, 37 measured | Right side |
|---|---|
| Sign from the body | 32 (86%, 95% interval 72 to 94%) |
| The reader's name | 35 |
| Always forward or sideways | 19 |

**The first prediction holds, just (85%). The third fails.** The body and the reader disagree on five tricks, and the body is right on one of them (s4n7), not on half. On u2n7 both are wrong. With the Amsterdam runs, on which the measure was built, the sign is right on 56 of 62.

At least two of the five errors look like the measure taking the entry for the flip: a round-off before a back flip (t4n4) and a handstand on the bar before the swing (u4n4, where the sign is zero and counts as wrong). This was seen after the result, and the measure was not changed.

So the body alone reads the direction of a flip without any training, on about nine tricks in ten when the crop holds the athlete. It is not yet a reason to correct the reader's name. The crop lost 12 of the 78 tricks of these runs.
