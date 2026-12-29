# Does a newer body model count twists better?

**Question.** The body that we rebuild with NLF has the twists right on 37 of 57 clips when the flight is marked, pictures alone on 50. Is SAM 3D Body, which its authors report as much better on people upside down, better on the same clips?

**Why now.** On the names that the author gives twice, four of the reader's five errors are about the direction of the body or the twists. The author has chosen this direction: no training, better reconstructions and better questions to the reader.

**Status: development.** The 57 clips were opened on 23 December. Whatever comes out needs new runs before a claim.

**Method.** The same square crops, the same marks of take-off and landing, the same counter and the same counts checked by the author. Only the body model changes: SAM 3D Body (DINOv3-H+, body decoder only), one picture at a time, on the PC of the author.
1. One orientation of the picture.
2. Four orientations with the same path search as for NLF, if one orientation is not enough. Without an uncertainty from the model, the search uses the smoothness only.
We also report the error of facing against the reference scenes, on the clips that have one.

**Prediction.** Twists 43 of 57 and flips 45 of 57 with one orientation, against 37 and 32 for NLF.

**Rule, fixed now.** 45 twists or more: it replaces NLF and goes to the test with the reader. 38 to 44: it goes to the reader only as a second opinion beside NLF. 37 or fewer: dropped.

**Then: the reader.** Ways to give the body to the reader, and other ways to ask, are compared on runs that are already marked, one plan per comparison. The best one is run once on new runs that the author marks without a list.

**Licence.** SAM 3D Body is used under Meta's SAM License, accepted by the author on 27 December, and must be acknowledged in the paper. No clip leaves the author's machines for this step.

## Result, one orientation

**38 twists and 35 flips of 57, against 37 and 32 for NLF. We had predicted 43 and 45.** By the rule it can only be a second opinion.

**Why so close (seen after the result).** The two bodies give the same measure: the median gap is 0.02 of a flip and 0.03 of a twist, and 88% of the clips are within a quarter turn on each. Two models made in different ways would not share the same errors on most clips. So on these clips the body is mostly not what fails. The measure is smaller than the count of the judge: a castaway backflip turns 0.64 between the marks, a webster 0.81, a back toss 0.46, all "one flip" for a judge. The athlete turns before the feet leave the ground and after they touch it, and our counter rounds what is left to the nearest half.

This corrects our earlier guess, in this project and in the paper, that wrong facing of the video body is the main cause.

## Next step, written before it is run: from measured turns to a judge's count

On the 28 development clips only, we choose: how many hundredths of a second to add before the take-off and after the landing (0 to 0.30), an amount to add to each measure (0 to 0.35 of a turn), and whether flips and twists round to a whole or a half. The best on the 28 (flips and twists right together, ties to the smallest change) is then applied once to the 57, for both bodies.

**Prediction for the 57, with SAM 3D Body:** flips 46, twists 43. The 57 have been opened, so this stays development.

## Result of the new rule

| 57 clips | Flips right | Twists right | Both |
|---|---|---|---|
| One flip, no twist | 28 | 28 | 16 |
| NLF, old rule | 32 | 37 | 20 |
| NLF, new rule | 48 | 39 | 34 |
| SAM 3D Body, old rule | 35 | 38 | 23 |
| SAM 3D Body, new rule | 50 | 42 | 38 |
| Pictures alone (23 December) | 53 | 50 | 47 |

The rule chosen on the 28 clips for SAM 3D Body: one thirtieth of a second more on each side, 0.2 of a flip added, both counts rounded to whole turns. Predicted 46 and 43. On the 28 it goes from 9 to 21 with both right. For SAM 3D Body on the 57, flips gain 16 and lose 1, twists gain 9 and lose 5: on twists the gain is not shown. Of the 29 clips with a twist it has 17. Rounding to whole turns gives up the half twists.

**Body beside pictures (exploratory).** On twists both agree on 38 clips and are right on 37. On the 19 others the pictures are right on 13 and the body on 5, and these 5 are among the 7 twist errors of the pictures. On flips they agree on 53, right on 50; on the 4 others the body is never right.

So the body is not a better counter than the pictures. It is an alarm: where it agrees the twist count can be trusted, where it does not a second look has something to find.

**Four orientations (step 2).** The same procedure gives the same rule and 50 flips, 43 twists, 39 both of 57, against 50, 42 and 38 with one orientation, for four times the work. We keep one.
