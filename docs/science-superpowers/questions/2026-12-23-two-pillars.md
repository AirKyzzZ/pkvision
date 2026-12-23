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
