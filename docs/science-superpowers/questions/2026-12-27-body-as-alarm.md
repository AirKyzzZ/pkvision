# On whole runs, does the body show which counts and names of the reader to look at again?

**Question.** On 57 clips the body agrees with the pictures on 38 twist counts, and 37 of these are right; it catches five of the seven errors of the pictures. Does this hold on tricks of whole runs, filmed from far, with moves joined to each other?

**Data.** The 31 runs that the author marked without a list, 178 tricks matched with the reader. Counts of the judge are known for 126 flips of the first 26 runs, where the reader has both counts right on 116.

**Method.** The athlete is followed and cropped as for the trained classifier, with larger pictures. SAM 3D Body, one orientation. The rule chosen on the 28 catalogue clips, unchanged: 0.2 of a flip added, whole turns, one thirtieth of a second on each side. The start and the end of each trick come from the reader. No name or count of the judge is used before the score.

**Measures.**
1. Flips and twists of the body against the judge.
2. Of the errors of the reader in counts, how many the body contradicts, and how often it contradicts a right count.
3. Names: the share right where the body agrees with the counts of the reader, and where it does not.

**Prediction.** Flips right on 80%, twists on 70%. The body contradicts 7 of the 10 count errors and 35% of the right counts. Names 83% right where it agrees, 65% where it does not.

**Rule.** If names are right on at least 15 points more where the body agrees than where it does not, the tricks that it contradicts go back to a reader who is shown the measured turns. If not, the body is kept for single clips.

**Limits.** Known runs: development. The best possible gain is small: 16 of the 25 wrong names of flips have the right counts, and no count can correct those.

## Result

132 of the 178 matched tricks are flips with a reading of the counts, and all 132 have a body. The names are scored on these 132, the counts on the 125 where the judge's counts are known.

| | Body right | Reader right |
|---|---|---|
| Flips | 106 of 125, 85% (77 to 90) | 122 |
| Twists | 103 of 125, 82% (75 to 88) | 118 |

Predicted: 80% and 70%. The body contradicts 2 of 3 flip errors and 5 of 7 twist errors, and 18 right counts on each.

**Names: 77 of 90 right where the body agrees with both counts (86%, 77 to 91), 26 of 42 where it does not (62%, 47 to 75).** Predicted 83% and 65%. The gap is 24 points, Fisher p = 0.003, over the bar of 15.

Exploratory: the alarm adds to the agreement between readers. Where the readers differ, 16 of 22 names are right if the body agrees and 9 of 21 if it does not. Where they agree, 61 of 68 and 17 of 21.

**Limits.** Known runs. Some alarms come from the crop: on at least one trick (a double cork) it follows spectators, not the athlete. An alarm can therefore mean a hard view as much as a wrong count.
