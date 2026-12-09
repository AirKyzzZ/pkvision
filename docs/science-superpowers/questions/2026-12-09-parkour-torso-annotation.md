# Does the diving recipe carry to parkour? Hand-clicked shoulders and hips on parkour frames

**Research question:** Starting from the MPII HRNet-w32 (arm M of the bake-off), does fine-tuning on 100 to 300 parkour frames with hand-clicked shoulders and hips make the skeleton read the torso right on parkour frames it never saw, and does that raise the exact flip count on the 47 gold parkour clips, with the gap-aware counter unchanged?

**Background / motivation:** The goal is a model that names the trick in a clip. The name is decoded from cues (flip count, twist count, direction and others): with perfect cues the decoder finds the right trick 73% of the time (May, 67 clips). The weak link is reading the cues from video. On the 47 gold clips no skeleton counts flips clearly better than always answering one flip (31 against 28 at best, `probes/2026-12-07-skeleton-bakeoff-results.md`), and the November direction review lists pose and counter failing on the rotation itself among the causes. On dives the same failure was fixed by 300 annotated diving frames: 0.49 to 0.845 exact somersault counts (`probes/2026-12-07-pose-learning-curve-results.md`). The diver training does not carry to parkour, and no parkour frame has hand-annotated joints. This pilot tests the same recipe on parkour frames. The owner agreed to click the frames on 2026-12-09.

**Hypotheses:**
- H0: the recipe does not carry. On the test frames the fine-tuned network reads the torso axis right no more than 10 points above M.
- H1: it carries. At the largest size labelled, the fine-tuned network is at least 20 points above M on the test frames, and reaches 36 of 47 on the gold clips (the constant answer gets 28).
- Prediction, written before any frame is labelled. Torso axis right on the test frames: M 40%, RTMPose-x 55%, the diver-trained H 35%, fine-tuned on 100 frames 70%, on 300 frames 78%. Gold clips: 33 of 47 at 100 frames, 35 at 300. Low confidence.

**Population & unit of analysis:**
- Frames: 350 frames, one per clip, from 350 Parkour Theory clips drawn at random (seed 0) among the 1,474 clips of the attribute manifest that are neither gold nor in the blind queue. The frame is drawn uniformly in the middle 60% of its clip. The first 50 are test frames and are never trained on. The next 300 are training frames, used as nested sets of 100, 200 and 300 as far as the owner labels them.
- Clips: the 47 gold clips of the November probe, one flip count per clip.

**Key variables (operationalized):**
- **Labels:** the owner clicks left shoulder, right shoulder, left hip, right hip, the athlete's own sides, on `data/labeling/torso_2026-12/label.html`. A hidden point is placed where he estimates it. Frames he marks unusable are dropped and counted. Frames where he marks left and right uncertain are kept: the torso axis does not depend on the sides.
- **Outcome A, torso axis on the 50 test frames:** each skeleton runs on the frame inside the largest person box of the detector, as in the pipeline. The axis goes from the middle of the hips to the middle of the shoulders. It is right when the four joints have a confidence of 0.3 or more and the axis is within 20 degrees of the clicked one. No box or a low confidence counts as wrong. Also reported: share of frames with a torso read at all, share off by more than 90 degrees, median error, and share of frames where the clicked torso lies outside the detector's box.
- **Outcome B, flips on the 47 gold clips:** `count_flips` exact against the clip's label, stored boxes, crop without rotation. References on the same clips: RTMPose-x 30, M 27, RTMW-x with rotations 31, constant 28.
- **Arms:** M (starting weights), RTMPose-x, H, and M fine-tuned at each size labelled.
- **Fixed for every size:** the recipe of the diving curve: same starting weights, 128,000 training samples, batch of 8, learning rate 0.000125 divided by 10 at 80% and 95%, same augmentation, last checkpoint scored. The loss is on the four clicked joints only.
- **Training crop:** the detector's largest person box when it holds the four clicked points. Otherwise a square centred on the clicked torso, of side K times the larger of torso length and shoulder width, K being the median of that same ratio on the training frames whose box holds the four points.

**What counts as an answer:** outcome A at each size against M, on the same frames, with the count of frames gained and lost. Outcome B against the references. All of it is exploratory: 50 frames give an interval of about 14 points either side, and 47 clips only show a large effect. A strong gain on A without a gain on B says the skeleton is not what limits the count on parkour.

**Scope & exclusions:**
- Flips only. Twists are reported with the frozen rule, for information.
- No change to the counter, no window detection, no new detector.
- The 36 blind-queue clips are left out of the frames and are not touched.
- At most three trainings, about 1 h 30 of the card each, behind the guard.

**Known limits:**
- The gold labels come from the FIG list and two model votes. The owner has not verified them, and the 47 clips have been read before.
- One annotator, and left and right are hard to tell on a tucked body.
- 321 of the 350 frames are 256 by 256 crops. Fine detail is limited.
- The starting weights were trained on MPII (research use), and Parkour Theory allows use with credit but no redistribution of its videos. The fine-tuned weights are for measuring, not for shipping. The frames are not committed.

**Open questions for prior-work survey:** none new. The recipe and its settings come from the diving curve.
