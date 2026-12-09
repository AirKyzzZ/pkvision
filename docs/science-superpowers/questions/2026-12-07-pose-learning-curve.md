# How many annotated images does a diver-level skeleton need?

**Research question:** Starting from the MPII HRNet-w32 (arm M of the bake-off), how does the exact somersault count on the 200 development dives grow when the model is fine-tuned on 300, 1,000 and 3,000 annotated diving images, with the gap-aware counter unchanged?

**Background / motivation:** The bake-off (`probes/2026-12-07-skeleton-bakeoff-results.md`) found that no off-the-shelf skeleton reaches the diver-trained one, and that the same HRNet-w32 goes from 0.49 to 0.88 once trained on 5,570 annotated diving images. The diver training does not carry over to parkour, so parkour will need its own annotated images. This measure sizes that annotation job: a few hundred frames, or a few thousand. The owner approved the training on 2026-12-07.

**Data:** ExPose, the public part of NS-AQA's training set, is locked to its authors' organisation (the owner's account was refused on 2026-12-07). The substitute is SMART (Chen et al., SportsCap, IJCV 2021): competition diving frames with manually annotated 2D poses, public download, CC BY-NC-SA 4.0. 35,269 of its diving frames have an image in the archive and the four torso joints placed, from 21 source videos. Non-commercial, so the trained weights are for measuring only: not committed, not shipped, nothing redistributed.

**Hypotheses:**
- H0: no size gains 10 points over arm M without rotation (0.49). Images from another diving set do not buy the level.
- H1: the count rises with the number of images, and 3,000 images reach 0.75 or more.
- Prediction, written before any training: 0.65 at 300 images, 0.72 at 1,000, 0.78 at 3,000. Low confidence: SMART's joint conventions and footage differ from NS-AQA's.

**Population & unit of analysis:** one development dive with its official somersault count, the same 200 dives as the bake-off, the same stored box per frame.

**Key variables (operationalized):**
- **Outcome:** exact somersault count per dive, `count_flips(keypoints, 25)` against `ss_no / 2`, crop without rotation.
- **Factor:** number of annotated SMART diving frames used for fine-tuning: 300, 1,000, 3,000. The sets are nested: 3,000 frames are drawn at random across 20 source videos, and each smaller set is the start of the larger one.
- **Labels:** SMART's 25 joints give 14 of the network's 16 MPII joints. Upper neck and head top have no label and carry no loss. The counter reads shoulders and hips only.
- **Fixed for every size:** same starting weights (arm M), same network, same schedule of 128,000 training samples, Adam, learning rate 0.001 scaled to the batch size, divided by 10 at 80% and 95% of the schedule, NS-AQA's augmentation (rotation factor 30, scale factor 0.25, horizontal flip). The last checkpoint is scored. No checkpoint is chosen on the dives.
- **Batch size:** the largest of 8, 16, 24, 32 that keeps the card under 3,000 MiB, measured on random tensors before any training.
- **Two draws:** each size is trained twice, on two random draws of 3,000 frames (264 frames in common), if the whole stays under the 10 GPU hours approved. Otherwise one draw, and the report says so.
- **References on the same dives:** arm M without rotation (0.49), arm H (0.88, 5,570 images of another set).
- **Diagnostic, no decision weight:** share of joints within 10 pixels on 500 SMART frames from one source video held out of every training set, along the schedule. It tells whether a size was still improving when training stopped.

**What counts as an answer:** the curve itself, read against the two references. All numbers are exploratory and tuned: they come from the development dives. With 200 dives, two sizes closer than about 7 points cannot be told apart. No confirmation on untouched dives in this round.

**Scope & exclusions:**
- No parkour annotation, no change to the counter, no rotation variant, no new detector.
- The other SMART sports (vault, bars, beam, pole vault, high jump) are not used here. Whether they help parkour is a separate question.
- No untouched dive is fetched. The 36 blind-queue clips are not touched.
- 10 GPU hours at most, behind the GPU guard.

**Known limits:**
- SMART is not the set NS-AQA trained on. A curve that stays under 0.88 may reflect footage and annotation conventions as much as image count.
- Arm H may have seen the same broadcasts as the development dives. SMART holds Olympic and world championship footage too, and its overlap with the development dives has not been checked.
- The schedule is far shorter than NS-AQA's 210 epochs. The diagnostic above shows whether the largest size was cut short.
- Frames of one video look alike, and six videos give most of the frames, so 3,000 frames carry less variety than 3,000 unrelated images.
- Diving is not parkour. The curve gives an order of magnitude for the annotation job, not a guarantee.

## Addendum, 2026-12-09: under 300 images

Written after the first draw was scored (`probes/2026-12-07-pose-learning-curve-results.md`): 0.845 at 300 images, 0.87 at 1,000 and at 3,000. The knee is under 300, so two sizes are added below it. They were chosen after seeing those results, and nothing has been trained at these sizes yet.

- **Added sizes:** 100 and 30 images, the first 100 and the first 30 of the same draw. Everything else stays as above: same starting weights, same 128,000 training samples, same batch of 8, same augmentation, last checkpoint scored, crop without rotation.
- **Prediction, written before training them:** 0.81 at 100 images, 0.72 at 30. Low confidence: the first predictions were 9 to 20 points too low.
- **What it tells:** the smallest annotation job that still carries most of the gain on dives.
- **Known limit:** with 128,000 samples, each of the 30 images is seen about 4,300 times. A drop at 30 may come from that schedule as much as from the count.
- **Cost:** two trainings, about 3 h 40 of the card behind the guard. With the first draw that makes about 9 hours on this question, inside the 10 approved. The second draw stays skipped.
