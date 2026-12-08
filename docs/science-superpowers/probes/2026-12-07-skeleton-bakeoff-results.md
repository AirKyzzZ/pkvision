# Does a skeleton we could ship reach the diver-trained one? First round (2026-12-07)

Question: `questions/2026-12-07-shippable-skeleton.md`. **Exploratory.** Every number below comes from the 200 development dives or from parkour clips already used in November, so these are tuned numbers with no confirmatory weight. Numbers: `2026-12-07-skeleton-bakeoff-dev.json` and `2026-12-07-skeleton-bakeoff-parkour.json`. $0, about 3 h 20 of the RTX 2060 for the dives and 1 h 10 for the parkour readout. The dive segments were deleted afterwards; boxes and skeletons are kept.

## Answer

**No, for the three models tried.** The best one, ViTPose++ huge, is 15.5 points under the diver-trained HRNet. The question document says no confirmation is run when nothing comes within 10 points, so none is run.

Every model gets the same stored box per frame and the same counter (`count_flips`, unchanged).

| Skeleton, 200 development dives | Rotations | Somersault exact | 95% interval | Within half a turn | Only the reference right | Only this one right |
|---|---|---|---|---|---|---|
| **H**, NS-AQA HRNet-w32 trained on divers (reference) | none | **0.880** | 0.828 to 0.918 | 0.940 | | |
| V, ViTPose++ huge | none | 0.725 | 0.659 to 0.782 | 0.840 | 36 | 5 |
| V, ViTPose++ huge | best of four | 0.725 | 0.659 to 0.782 | 0.860 | 37 | 6 |
| C, RTMPose-x (ours) | best of four | 0.665 | 0.597 to 0.727 | 0.760 | 46 | 3 |
| W, RTMW-x | best of four | 0.665 | 0.597 to 0.727 | 0.765 | 47 | 4 |
| W, RTMW-x | none | 0.625 | 0.556 to 0.689 | 0.765 | 56 | 5 |
| M, HRNet-w32 MPII, no diver image | best of four | 0.600 | 0.531 to 0.665 | 0.745 | 61 | 5 |
| M, HRNet-w32 MPII, no diver image | none | 0.490 | 0.422 to 0.559 | 0.700 | 81 | 3 |

## What it says

- **The diver images are the lever, not the network.** M and H are the same HRNet-w32. M holds the MPII weights NS-AQA started from; H is what those weights became after 5,570 annotated diving images (3,000 from ExPose and 2,570 from the 2012 Olympics, NS-AQA supplementary, section 1.3). That training is worth 28 points against M with rotations and 39 against M alone.
- **A bigger general model buys little.** ViTPose++ huge is 6 points above RTMPose-x and still loses 36 dives the reference gets. RTMW-x, trained on more datasets than RTMPose-x, brings nothing.
- **Rotating the crop helps the weakest model only:** 11 points for M, 4 for RTMW-x, none for ViTPose.
- The gap is widest on fast dives. At 3.5 somersaults (56 dives): H 53, V 38, C 31, W 30, M 26.

## Parkour readout (no decision weight)

The same skeletons on the 47 gold parkour clips of the November probe, largest detected person, flip count against the trick's label. A constant answer of one flip is right on 28 of 47.

| Skeleton | Rotations | Flip exact, gap-aware counter | Flip exact, frozen counter | Twist exact, frozen rule |
|---|---|---|---|---|
| W, RTMW-x | best of four | 31/47 | 30/47 | 19/47 |
| C, RTMPose-x (ours) | none | 30/47 | 31/47 | 22/47 |
| V, ViTPose++ huge | none | 30/47 | 31/47 | 17/47 |
| V, ViTPose++ huge | best of four | 28/47 | 33/47 | 21/47 |
| M, HRNet-w32 MPII | best of four | 28/47 | 27/47 | 14/47 |
| C, RTMPose-x (ours) | best of four | 27/47 | 30/47 | 20/47 |
| W, RTMW-x | none | 27/47 | 30/47 | 17/47 |
| M, HRNet-w32 MPII | none | 27/47 | 20/47 | 11/47 |
| H, NS-AQA diver HRNet | none | 20/47 | 14/47 | 13/47 |
| H, NS-AQA diver HRNet | best of four | 20/47 | 13/47 | 9/47 |

- **The diver-trained skeleton does not carry over to parkour.** It is the worst of the five and under the constant answer. On the 28 single-flip clips it is right on 8, against 19 for RTMPose-x and 14 for the same network before the diver training.
- **No skeleton is clearly above the constant on these clips.** The best, RTMW-x with rotations, is right on 31 against 28. Double flips are read by none (0 or 1 of 7).
- **The ranking on the dives does not repeat here.** ViTPose++ huge, 6 points above RTMPose-x on the dives, is level with it on these clips, and the four general models sit within 4 clips of each other.
- Twists: always answering zero is right on 36 of 47, above every arm.
- On the owner's five clips, the frontflip and the gainer are counted right by every arm. No arm is right on all five.

## Limits

- **Tuned numbers.** The counter's flight cap and scale band were tuned on arms C and H, on these dives.
- **M is not the exact starting file.** NS-AQA started from the official `pose_hrnet_w32_256x256.pth`. M uses mmpose's HRNet-w32 trained on MPII, the same network and dataset under another training run (sha256 `6c4f923f…fc6319`).
- **RTMW-x confidences are on another scale** (about six times larger). They are multiplied by 0.157 to 0.167 on the dives and by 0.166 to 0.189 on the parkour clips so that their 95th percentile on the torso matches arm C's, the scale the counter's threshold was set on. The rule was fixed before any RTMW score was computed.
- **The reference has no rotation variant,** as in the confirmation.
- **Parkour clips:** 47 clips, about 59 frames each, labels from trick names, already used, windows not solved. A share of 47 has a 95% interval of about 14 points either side.
- **Licences were not the deciding factor.** None of the models tried reached the level, so whether RTMPose, RTMW or ViTPose weights could ship was not settled. The survey found their code under Apache-2.0 and their training data under mixed terms.

## What follows

H0 stands for the models tried: the level needs training on the bodies in question, and that training does not travel from diving to parkour.

The next question is how many annotated images of the target footage it takes. A first measure that costs no labelling: train the MPII weights on a tenth, a third and all of the 3,000 ExPose diving images (Nekoui et al., FALCONS, 2020; MPII format, 16 joints) and score each on the development dives. That gives the size of the labelling job to plan for parkour. The 2,570 Olympic images NS-AQA added are not released. ExPose sits on a Google Drive whose access is not confirmed, its licence is not stated and its images are broadcast frames, so it is for measuring only. It is training and needs the owner's yes.
