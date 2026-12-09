# How many annotated images does a diver-level skeleton need? First draw (2026-12-08), two smaller sizes added (2026-12-09)

Question: `questions/2026-12-07-pose-learning-curve.md`. **Exploratory.** Every number below comes from the 200 development dives, so these are tuned numbers with no confirmatory weight. Numbers: `2026-12-07-pose-learning-curve.json`. $0, about 8 h 30 of the RTX 2060 (5 h 20 for the first three sizes, 3 h 10 for the two added). The dive segments were deleted afterwards; skeletons, weights and training reports stay on the PC.

## Answer

**About a hundred.** Fine-tuned on 100 annotated SMART diving frames, the starting network goes from 0.49 to 0.86 exact somersault counts. With 300 frames it gets 0.845, with 1,000 and with 3,000 it gets 0.87, one point under the diver-trained reference. On 200 dives the four sizes from 100 up cannot be told apart from each other, nor from the reference. With 30 frames the count is 0.71: 22 points above the start and 15 under 100 frames, and the intervals of 30 and 100 do not overlap. The count breaks between 30 and 100 frames.

| Skeleton, 200 development dives | Annotated diving frames | Somersault exact | 95% interval | Within half a turn | Only the reference right | Only this one right |
|---|---|---|---|---|---|---|
| M, HRNet-w32 MPII, the starting weights | 0 | 0.490 | 0.422 to 0.559 | 0.700 | 81 | 3 |
| M fine-tuned on SMART | 30 | 0.710 | 0.644 to 0.768 | 0.805 | 36 | 2 |
| M fine-tuned on SMART | 100 | 0.860 | 0.805 to 0.901 | 0.900 | 13 | 9 |
| M fine-tuned on SMART | 300 | 0.845 | 0.788 to 0.889 | 0.925 | 13 | 6 |
| M fine-tuned on SMART | 1,000 | 0.870 | 0.816 to 0.910 | 0.935 | 9 | 7 |
| M fine-tuned on SMART | 3,000 | 0.870 | 0.816 to 0.910 | 0.940 | 9 | 7 |
| **H**, NS-AQA HRNet-w32 trained on divers (reference) | 5,570 of another set | **0.880** | 0.828 to 0.918 | 0.940 | | |

Every row gets the same stored box per frame, the same counter (`count_flips`, unchanged) and the crop without rotation. Each fine-tuned row is the last checkpoint of its training.

## Against what was written before training

- **H0 is rejected.** It said no size gains 10 points over M. The smallest size gains 35.5.
- **H1 holds in part.** 3,000 frames reach 0.87, above the 0.75 asked. The count does not visibly rise with the number of frames: 0.845, 0.87 and 0.87 differ by 5 dives, less than 200 dives can tell.
- **The predictions were too low at every size:** 0.65, 0.72 and 0.78 predicted, 0.845, 0.87 and 0.87 measured.
- **The two added sizes** were predicted after the first draw and before their training: 0.81 at 100 frames, measured 0.86, and 0.72 at 30 frames, measured 0.71.

## What it says

- **The annotation job is about a hundred frames, not thousands,** for footage as uniform as broadcast diving. The knee of the curve is between 30 and 100.
- **Thirty frames already carry half of the gain.** 0.71 against 0.49 at the start and 0.86 to 0.87 from 100 frames up.
- **More frames still improve the joints, not the count.** On the 500 held-out SMART frames, the share of joints within 10 pixels is 0.677 before training, then 0.768, 0.835, 0.868, 0.876 and 0.903 from 30 to 3,000 frames. The counter reads four torso joints and is already served at 100.
- **Most of the gain comes early.** After 1,000 steps (6% of the schedule) the held-out share is already 0.84 to 0.87 from 100 frames up, and no size was still climbing when training stopped. The short schedule did not cut the curve.
- **At 30 frames the long schedule costs a little.** The held-out share peaks at 0.796 after 1,000 steps and slides to 0.768 at the end, each frame having been seen about 4,300 times. The rule scores the last checkpoint, so 0.71 is the count of the weaker one. An earlier checkpoint was not scored.
- **The gain is largest on fast dives.** At 3.5 somersaults (56 dives) the starting network is right on 18, the five sizes on 40, 49, 50, 53 and 52, the reference on 53.
- The fine-tuned networks and the reference do not miss the same dives: 13 against 9 at 100 frames, 13 against 6 at 300, 9 against 7 at 1,000 and at 3,000. At 30 frames it is 36 against 2.

## How it ran

- **One draw.** The second draw was skipped by the rule set beforehand: the first cost 19,123 GPU seconds and twice that passes the 36,000 approved. The spread between two draws is not measured.
- **Added sizes.** 100 and 30 frames are the first 100 and the first 30 of the same draw, trained on 2026-12-09 with nothing else changed. They cost 11,334 GPU seconds, which brings the question to 30,457, and ran without a pause.
- **Batch of 8,** learning rate 0.000125, 16,000 steps, 128,000 samples per size, about 24 images per second. The memory test measured 8 only: the card then held 2,004 MiB, the projection for 16 was 3,266 MiB, over the 3,000 limit, so 16 was not tried.
- **Interruptions.** The trainings gave the card to other jobs four times, and a shutdown of the PC cut the first one. Each restart resumed from a checkpoint at most 500 steps old, with the sampling generator restored.
- **Checks.** Before training, the stored skeletons of the bake-off were reproduced (median torso shift 0.000 px on two dives). Every size starts from the same held-out share (0.677). Each set of weights matches the hash in its report, each size has its 200 skeleton files, and the score run twice gives the same file.

## Limits

- **Tuned numbers, one draw.** Differences under about 7 points mean nothing here.
- **One set of 30 frames.** Another 30 frames could give a different count, and at this size the choice of frames should matter most. The break between 30 and 100 is read on a single draw.
- **Possible shared footage.** SMART holds Olympic and world championship broadcasts, like the development dives. Whether the training frames show the same competitions as the dives was not checked. If they do, 300 frames of other footage would buy less.
- **Uniform footage.** Broadcast diving has fixed cameras, bare bodies and plain backgrounds. Parkour clips vary far more, so parkour will likely need more frames than this.
- **No control arm.** Nothing here fine-tunes the same network on frames that are not dives. The measure shows that 300 diving frames are enough, not that they have to be dives.
- **Not read on parkour.** The diver-trained reference was the worst skeleton on the parkour clips of the bake-off. These fine-tuned weights were not tried there.
- **Weights are for measuring only.** SMART is CC BY-NC-SA 4.0: the weights are not committed and not shipped.

## Reproducing

- Code: `scripts/probe_pose_curve.py` at commit `6c8bf13` (`130eb9a` for the two added sizes, which only extends the list of sizes), commands `prepare`, `bench`, `train --n N --seed 0`, `pose --n N --seed 0`, `score`. Seed 0 for the draw, the split and the sampling.
- Environment: Python 3.11.9, torch 2.7.1+cu126, numpy 2.4.6, OpenCV 5.1.0, one RTX 2060 6 GB.
- Data: `SportsCap_Dataset_SMART_v1.zip` (6,978,452,399 bytes, sha256 `d822b39757a23ef7352563fa2b7f2d50ded8cfe93c12f2e2f3787477f02f6fff`) and `.z01` (10,737,418,240 bytes, sha256 `4aa55ac0d40c9a4c06c7927ca12b0263c4362a3c04cd209a0a2a4726febd7cb6`) from the SportsCap authors' public Drive. 3,000 training frames and 500 held-out frames are drawn from the 35,269 eligible diving frames.
- Weights: sha256 of each size in the JSON under `runs`. Starting weights: mmpose HRNet-w32 MPII, as arm M of the bake-off.

## What follows

The curve question is closed with these five sizes. The SMART archives and extracted images can be deleted; weights and reports stay on the PC for measuring.

For parkour, the direct test is the same recipe on 100 to 300 parkour frames with hand-clicked shoulders and hips: `questions/2026-12-09-parkour-torso-annotation.md`. Its frames are drawn and its labelling page is ready; it waits for the owner's clicks.
