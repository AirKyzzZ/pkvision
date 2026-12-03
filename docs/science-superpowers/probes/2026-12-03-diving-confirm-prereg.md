# Do the diver-trained skeleton and the gap-aware counter hold on fresh dives? Pre-registration (2026-12-03)

Written and committed **before** any fresh dive was fetched. Thresholds are not to be changed after seeing results; anything added later is reported as exploratory.

## Why this test

The pilot (`2026-11-26-diving-counter-results.md`) found that our frozen counter with our RTMPose skeletons counts somersaults worse than a constant answer on 200 MTL-AQA dives. Two fixes were then developed **on those same 200 dives**, which makes every number below a tuned number:

| Chain, 200 development dives | Somersault exact |
|---|---|
| RTMPose + frozen counter | 0.240 |
| RTMPose + gap-aware counter (`core/pose/gap_aware.py`) | 0.665 |
| Diver-trained HRNet + frozen counter | 0.565 |
| **Diver-trained HRNet + gap-aware counter** | **0.880** |
| Constant (2.5 somersaults) | 0.510 |

On the same dives the two skeletons, both with the gap-aware counter, split as: both right 130, only HRNet 46, only RTMPose 3, neither 21.

By true somersault count, gap-aware counter, development dives:

| Somersaults | Dives | HRNet | RTMPose |
|---|---|---|---|
| 2.0 | 29 | 0.79 | 0.48 |
| 2.5 | 102 | 0.86 | 0.76 |
| 3.0 | 4 | 4/4 | 3/4 |
| 3.5 | 56 | 0.95 | 0.55 |
| 4.5 | 5 | 4/5 | 3/5 |

**Questions:** on dives never used, (1) does the chain "diver-trained HRNet + gap-aware counter" count somersaults at 0.80 or better, and (2) is the skeleton model the lever, at equal counter?

$0. About two hours of the RTX 2060 behind the GPU guard. Segments are fetched from the public source videos, used on the PC only, and deleted after scoring.

## Data

- **Labels:** the same MTL-AQA annotations as the pilot (`ss_no` in half turns).
- **Pool:** the dives of the nine 720p source videos that are not among the 200 development dives (listed in `2026-11-26-diving-counter-dev-dives.json`): 777 fetchable dives.
- **Sample:** 200 dives drawn by true somersault count, in sha1 order with the salt `mtl-confirm`: 35 at 2.0, 45 at 2.5, 35 at 3.0, 45 at 3.5 and 40 at 4.5. The 4 pool dives at 0.5 and 1.5 somersaults are left out. Frozen in `fresh()` of `scripts/probe_diving_confirm.py` at commit `1268d36`. The drawn list holds 147 untwisted dives, 34 at 1.5 twists and 19 at 2.5.
- **A dive that cannot be fetched** after three tries is replaced by the next one of its somersault count. If a count runs out, the sample is smaller; nothing else is drawn.
- **Fixed size.** No extension, and no score is computed before every sampled dive has its skeletons (`score` refuses otherwise). The roughly 575 remaining pool dives stay untouched for later confirmations.
- **Frames:** the annotated range of each dive, as in the pilot.

## Method, frozen

- **Athlete:** YOLOX-x through rtmlib, the largest person box of each frame. A frame with nobody detected stays empty for both arms.
- **Arm H (primary):** HRNet-w32 trained on divers by the NS-AQA authors, weights `diver_pose_model_best.pth` (sha256 `6ed228d7…17c8aef`, checked at load), on a square crop of 1.25 times the box resized to 256 pixels. Its shoulders, hips and head top are mapped to the COCO slots the counter reads (`scripts/diver_pose.py`).
- **Arm C:** RTMPose-x, best of four rotations of the crop by mean keypoint confidence, as in the pilot.
- **Counter:** `count_flips(keypoints, 25)` of `core/pose/gap_aware.py` as merged at `d7f0e91`, default parameters, unchanged for both arms.
- **Gate before posing fresh dives:** `check` re-poses two development dives with this script and must reproduce their stored skeletons (median torso shift at most 1 pixel, same flip count) on both arms. A bug found by the gate is fixed and reported; it does not change this registration.

## Metrics and decision rules

**Exact somersault accuracy** over all sampled dives. A dive the counter does not answer counts as wrong.

1. **Chain (arm H):**
   - **chain validated for somersaults:** at least 0.80;
   - **chain fails:** under 0.60;
   - **inconclusive:** otherwise.
2. **Skeleton as the lever (H against C, same dives, same counter):** confirmed if H is at least 10 points above C **and** the exact two-sided McNemar test on the discordant dives gives p < 0.01.

Two confirmatory claims. The first is a threshold on a point estimate, reported with its 95% Wilson interval; the second is the only test, at 0.01.

Reported alongside, with no decision weight: accuracy by true somersault count, accuracy within half a turn, the answered share, the frozen counter on both arms, the twist count of the frozen rule on both arms, and the constant answer (0.225 on this sample).

## Predictions

- **Arm H: 0.84, verdict "validated".** The development rates applied to this sample's mix give 0.88. I take some off because the counter's flight cap and scale band were tuned on these development dives, and because the 3.0 and 4.5 rates rest on four and five dives while those two counts make up 75 of the 200 fresh dives.
- **Arm C: 0.60** (0.63 by the same projection).
- **Lever: confirmed.**

What would contradict this: arm H under 0.80 means the development figure was inflated by tuning or by the sample's mix; under 0.60 means the chain does not hold. A gain under 10 points means the counter, not the skeleton, carried the improvement.

## What follows

- **Validated and lever confirmed:** the skeleton on tucked, inverted bodies is the main lever. Next is the transfer to parkour: the diver model on the owner's clips with known tricks, then on gold clips, as a new pre-registered test. Twist counting across gaps comes after.
- **Inconclusive:** read the errors by somersault count on these fresh dives (exploratory), fix on the development dives, confirm on untouched ones.
- **Fails:** the development result was overfit. Back to the development dives before anything is tried on parkour.

## Known limits, stated in advance

- **Not a generalisation test of the pose model.** NS-AQA trained it on diving footage, possibly from these same broadcasts. A pass says the chain works on broadcast diving, not on parkour.
- **Somersaults only.** The gap-aware counter does not count twists; the twist figures reported are the frozen rule's and are expected to be poor.
- **The sample is balanced by somersault count**, so its accuracy is not comparable to the pilot's or to NS-AQA's published 97.3%.
- **3.0 and 4.5 somersaults were almost absent from development** (9 dives), so those two counts are the least predictable part.
- **Licence.** The NS-AQA model and weights are for non-commercial use. They are not committed, and a product could not ship them: at best they show what a pose model trained on inverted bodies buys.
- **Same athlete selection as the pilot.** A spectator picked instead of the diver counts as a failure of the chain.

## Deviations

Any deviation is written in the results and makes the affected figure exploratory.
