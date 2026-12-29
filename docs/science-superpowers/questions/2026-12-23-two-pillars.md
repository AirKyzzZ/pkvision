# Two pillars: a rebuilt body, and a vision-language model

The paper rests on two ideas. A trick can be read from the physics of a rebuilt body, with no example of that trick. And a vision-language model brings an understanding of pictures, words and rules that we did not have to train. This page tests what each one gives, alone and together. Written before any reading or count below.

## Test A. Fresh clips, no catalogue

**Clips.** The catalogue clips with counts that three agents agreed on from the text: 28 for development, 57 for the test. A wider set of 134 test clips, with less sure truth, is secondary. No reader sees the name, the catalogue or the counts.

**Arms.**
1. Constant: one flip, no twist.
2. Body alone: 3D body from video (NLF), the geometric counter, flight found by the counter.
3. Body, with take-off and landing marked by a vision-language reader who gives no count.
4. Pictures alone: a vision-language reader.
5. Pictures and body: the same pictures, with the 3D body drawn from a fixed side view and its measured turns.

**Development.** Arms 2, 3 and 5 may be adjusted on the 28 clips only, then the code and prompts are fixed by a commit.

**Primary, on the 57 test clips, twists right within a quarter turn.** (a) Arm 3 against the constant: does the rebuilt body read twists on fresh clips? (b) Arm 5 against arm 4: does the body help the reader? Sign tests, both reported whatever they say.

**Secondary.** Flips; the 28 clips that have a twist; the wide set; arm 2.

**Predictions.** Constant 27 flips and 29 twists of 57. Arm 2: 32 and 28. Arm 3: 44 and 35. Arm 4: 52 and 45. Arm 5: 53 and 46. So I expect (a) not proven at this size, and (b) no difference.

## Test B. Tricks that do not exist

**Why.** A system that learned names cannot name a trick nobody has done. A system that reads physics should still describe it.

**Material.** Computer-made flights of one body, never seen before: 12 pairs of flips and twists that have a name in our tables or catalogue, and 12 that have none, such as three flips with four twists. Our own search of 2,397 names found none for these 12; a name may exist elsewhere. Directions, camera angles, body shapes and tilt vary by a fixed seed. The movements are drawn by rule. They are not real performances and not checked against what a human can do.

**Arms.** (1) The counter on the exact skeleton. (2) The counter with growing error in the body's orientation and at lower frame rates. (3) A vision-language reader on drawn pictures of the body, no catalogue. (4) A lookup that can only answer with a pair that has a name: its best possible result on the 12 unnamed ones is zero, by construction.

**Measure.** Flips and twists both right. **Predictions.** Arm 1: 24 of 24. Arm 2: still 90% at 18 degrees of error, the distance measured between our video body and the 3D scenes, and under 50% at 45 degrees. Arm 3: 9 of 12 named, 5 of 12 unnamed, twists being the weak point.

**What this cannot show.** Arm 1 is close to a check of the code, since the same geometry draws and reads the flight. The drawn body has no blur, no clothes and no background. A pass says that the description is open to new combinations, not that real new tricks are read from video.

## Result of test B, 2026-12-23

| Arm | 12 pairs with a name | 12 pairs without | Predicted |
|---|---|---|---|
| Counter, exact skeleton | 12 | 12 | 12 and 12 |
| Vision-language reader, drawn pictures, no catalogue | 12 | 12 | 9 and 5 |
| Lookup of known pairs, best possible | 12 | 0 | 12 and 0 |

Flips and twists both right. The reader named one direction wrong (a side flip with five twists read as forward).

Counter with simulated orientation error, 30 pictures a second, error lasting 0.1 s: 100% at 18 and 25 degrees, 97% at 35, 82% at 45, 51% at 60. At 18 degrees it falls to 85% at 15 pictures a second and 54% at 10, where even the exact skeleton gives 54%.

**Predictions missed.** I expected the reader to fail on more than half of the unnamed pairs: it failed on none. I expected under 50% at 45 degrees: it was 82%.

**Limits.** One reading per clip, 24 clips, one drawn body with a face, a chest patch and a back line that make the twist easy to see, no blur, no background, 30 pictures a second. With 12 of 12, the 95% interval still starts at 76%. The simulated error is random and has no lasting bias or left-right swap, which real body models do have. The result shows that neither route needs a name to describe a movement. It does not show that new tricks are read from real video.

## Test A, development round, 2026-12-23

On the 28 development clips (27 with a rebuilt body; the last one is still running): 

| Arm | Clips | Flips | Twists | Twists on twisting clips |
|---|---|---|---|---|
| Constant | 28 | 19 | 17 | 0 of 11 |
| Body alone | 27 | 10 | 11 | 1 of 11 |
| Body, flight marked by a reader | 27 | 12 | 18 | 4 of 11 |
| Pictures alone | 28 | 26 | 17 | 2 of 11 |

The reader sees flips and misses fine twists. The body measures twists better than it measures flips: it says 1.8 for two, 3.2 for three, 3.5 for four. Its flips come out short, because the trunk leans at take-off and landing and a swing on the bar is not counted. Reader or body has the twist right on 21 of 27 clips, so there is room for them to help each other.

**Fixed now, before any reading or count on the 57 test clips.** Arms 2, 3 and 4 and the marking of the flight run as they did here, with no change. Fingerprints (SHA-256, first 16): counter `9d4650c984df7a2c`, body path `6cbcdada8a28513c`, geometry `d328460f0f39d0da`, reader prompts `f6c5b0734a05ea9b`. Arm 5 is still being tuned on the development clips and will be fixed by its own commit.

**Arm 5, development, same day.** On the 28 clips, pictures and body give 27 flips and 19 twists, against 26 and 17 for pictures alone. Twists: four clips gained, two lost. With the last clip, the marked body has 13 flips and 19 twists, the body alone 11 and 11.

One version was tried and it is kept. The readers were told what the practice clips showed: the measured flip runs short, the measured twist is the better number on fast twists. Fixed now, before any body of a test clip is drawn or counted: note to the readers `aa0afa8692ce8788`, drawing program `9b33ba25bc441225`, same reader prompts as above. The predictions at the top stay as they are.

> The measuring tool. For each clip also open ~/pkvision-work/pillars/body/ID.jpg. A program rebuilt the athlete's body in 3D from the video and drew it from a fixed side view, looking along the axis of the flip, for the flight only. Face and white patch are on the front, the black line is on the back. Under each drawing are the frame number, and the turns measured since take-off: flip (head over heels) and twist (around the long axis of the body), in full turns. How to use it: look at the pictures first and write your own count. Then compare. The measured flip often comes out short, 0.3 to 0.9 for one full flip, because the trunk leans at take-off and landing and a swing on a bar is not counted: for flips trust the pictures. The measured twist is the better number on fast twisting moves: it is usually within a quarter to a half turn, and rather too low than too high (about 1.8 for two, 3.5 for four). It can be wrong when the drawn body does not match the pictures: left and right swapped, a tucked body, an athlete who is hidden or small. If the two counts of twist differ, go back to enlarged single frames, follow the chest from one frame to the next, decide which one is right, and say why in the evidence.

## Written before the test is opened, 2026-12-23

The 57 test clips have been read from pictures and their flights are marked. Nothing is scored yet. No body of a test clip has been counted.

**What the paper will say.**
1. Marked body beats the constant on twists, and pictures with body beat pictures alone: the paper may say that the body reads twists from video and helps the reader.
2. Only one of the two holds: the paper claims that one only.
3. Neither holds, which is what I predict: the paper says that the body did not measurably help at this size. That is "not shown", not "it does not help".

"Beats" means a two-sided sign test under 0.05 on the clips where the two arms differ. In all three cases the abstract says that the full-run reader uses pictures only.

**One arm added now, secondary.** Pictures with the body of another clip. Each clip gets the drawn body and the numbers of another test clip, drawn by seed 20261223, with frame numbers stretched to its own flight. Same note to the readers. If this arm gains as much as arm 5, the gain comes from looking twice and not from the measurement. Prediction: 52 flips and 43 twists, two twists under pictures alone.

**One convention, from now on.** A cork is one flip and one twist, a double cork one flip and two twists. The FIG 2026 values, the French 2027 values and the owner's use agree. The old annotation of the FIG table (two flips and one twist) does not, and results that used it must be scored again before print.

## Result of test A, opened once, 2026-12-23

57 fresh clips, no name and no catalogue given. 95% intervals in brackets.

| Arm | Flips | Twists | Both | Twists on the 28 twisting clips | Predicted flips, twists |
|---|---|---|---|---|---|
| Constant | 27 (35 to 60%) | 29 (38 to 63%) | 15 | 0 | 27, 29 |
| Body alone | 31 (42 to 67%) | 35 (48 to 73%) | 21 | 14 | 32, 28 |
| Body, flight marked by a reader | 33 (45 to 70%) | 34 (47 to 71%) | 19 | 12 | 44, 35 |
| Pictures alone | 50 (77 to 94%) | 47 (71 to 90%) | 42 | 22 | 52, 45 |
| Pictures and body | 51 (79 to 95%) | 48 (73 to 91%) | 43 | 22 | 53, 46 |
| Pictures and the body of another clip | 50 (77 to 94%) | 47 (71 to 90%) | 42 | 21 | 52, 43 |

**Primary.** (a) Marked body against the constant on twists: 12 clips to 7, p = 0.36. Not shown. (b) Pictures and body against pictures: 2 clips to 1, p = 1.0. Not shown.

**This is outcome 3 of the rule written before the test.** The paper says that the body did not measurably help at this size.

**Secondary.** Pictures beat the constant on twists, 22 clips to 4 (p = 0.001). The right body does no better than the body of another clip, 2 to 1. The readers noticed wrong bodies and set them aside.

**Exploratory, after opening.** Agreement between body and pictures does not tell when a count is right: the pictures' twist is right on 31 of 36 clips where the marked body agrees, 16 of 21 where it does not (p = 0.47). The reader's own confidence looks more useful: 25 of 27 at high, 20 of 28 at medium.

**Limits.** The truth comes from names, read by AI agents, and some names count turns that the body does not make in the air. No person has checked these clips. With so few clips where two arms differ, only a large effect could have been seen.

## Exploratory, after the test: is it the formula or the body?

**Other counters on the same bodies and flights, 57 test clips.** None was fixed before the test.

| Counter | Flips | Twists | Both |
|---|---|---|---|
| Ours, as tested | 33 | 34 | 19 |
| Ours, corrected for tilt and tucked side flips | 34 | 32 | 19 |
| Rule of GoldToken, rebuilt from its text, three filter settings | 27 to 34 | 25 to 31 | 14 |

The corrected counter repairs the flips of the tucked triple side flip on the reference scene (0.98 to 2.99) and tucked side flips on drawn flights. It changes nothing on video.

**One fault at a time, 24 drawn flights, 18 degrees of error already added.** Without a fault: all right.

| Fault | Flips right | Twists right |
|---|---|---|
| Body faces backwards for one tenth of the flight | 100% | 35% |
| Left and right swapped for one tenth of the flight | 100% | 29% |
| 5% of single frames face backwards | 100% | 38% |
| Flight cut by up to 4 frames on each side | 85% | 100% |
| Flight cut by up to 8 frames on each side | 45% | 97% |

So short stretches of wrong facing break twists, and wrong flight limits break flips. General noise breaks neither. The formula is not the limit: the facing of the body and the limits of the flight are.

**Recount of the 35 Construct clips** (independent code). Both counts right: 28 with the reference body, 22 with the body from video, as reported. Two corrections: the reference body cut to the marked flight gives 25, not 27, and the best constant answer gives 12, not 7 ("no flip, no twist"). Whole-flip rounding was chosen afterwards; the planned rounding gives 24, 16 and 12.

## A human check of the 57 clips (rule written on 2026-12-23, before any answer)

The truth of the 57 test clips was read from names by AI agents. The owner, a current national judge, and a second judge from their club now check it, each alone, on a page that plays the clips without their names.

- 42 clips show one proposed count, because the name and the picture reader agree. 15 show two, in random order, without saying where each comes from. "Something else" and "cannot tell" are always possible.
- The human truth is the owner's answer. Clips marked "cannot tell" leave the comparison and their number is printed.
- The conditions already read are scored again on this truth, with the same counts, the same tolerance and the same two primary comparisons. No condition is run again. Both results are printed: the one from names and the one from the judge.
- With answers from the second judge, we print how often the two agree on flips and on twists, and the scores on the clips where they agree.
- Known weakness: a proposed answer pulls a person towards it. The 15 clips with two answers are the fairer part, and we print them apart.
- Prediction: the judge changes the truth on 5 to 12 of the 57 clips, most of them among the 15. The order of the conditions does not change, and the body is still not shown to beat the constant.

### Result of the human check (23 December 2026, evening, one judge)

The owner answered all 57 clips, none "cannot tell", in 23 minutes (median 4 seconds a clip). All 42 single proposals were confirmed. On the 15 clips with two counts: the name 8, the picture reader 5, neither 2. Seven counts changed (4 in flips, 4 in twists), all among the 15. Predicted: 5 to 12.

| 57 clips | flips, judge | twists, judge | both, judge | flips, names | twists, names | both, names |
|---|---|---|---|---|---|---|
| Constant (1, 0) | 28 | 28 | 16 | 27 | 29 | 15 |
| Body alone | 34 | 39 | 25 | 31 | 35 | 21 |
| Marked body | 32 | 37 | 20 | 33 | 34 | 19 |
| Pictures | 53 | 50 | 47 | 50 | 47 | 42 |
| Pictures and body | 54 | 52 | 49 | 51 | 48 | 43 |
| Pictures and another clip's body | 53 | 50 | 47 | 50 | 47 | 42 |

Primary comparisons on twists: marked body against constant 14 to 5, p = 0.064, not shown. Pictures and body against pictures 3 to 1, p = 0.63, not shown. Pictures against constant 25 to 3, p < 0.001. Body alone against constant 17 to 6, p = 0.035, but it was not a primary comparison and is not corrected, so we claim nothing from it.

On the 15 clips with two answers alone, twists right: constant 6, marked body 8, body alone 10, pictures 8, pictures and body 11, another clip's body 10. The high scores of the pictures come from the 42 clips where the judge was shown their answer and agreed.
