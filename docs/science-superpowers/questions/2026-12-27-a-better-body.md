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
