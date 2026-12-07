# Does a skeleton we could ship reach the diver-trained one on somersault counting?

**Research question:** With the gap-aware counter unchanged, does any pose model whose licence allows commercial use count somersaults on MTL-AQA dives within 5 points of the diver-trained NS-AQA HRNet?

**Background / motivation:** On 200 fresh dives the diver-trained HRNet with the gap-aware counter is exact on 0.875 of somersault counts, against 0.655 for our RTMPose skeleton with the same counter (`probes/2026-12-03-diving-confirm-results.md`). The skeleton is the lever. The NS-AQA weights are for non-commercial use and were trained on diving, so they are a reference, not something PKVision can build on. The owner's direction (2026-12-07): experiment with skeletons that could work at that level. The answer decides the next investment: adopt an existing model, or train one on tucked and inverted bodies.

**Hypotheses:**
- H0: no shippable off-the-shelf model comes within 5 points of the reference. They stay near RTMPose, and the level needs training on such bodies.
- H1: at least one shippable off-the-shelf model comes within 5 points of the reference.

**Population & unit of analysis:** one dive of the nine 720p MTL-AQA source videos, with its official somersault count. Selection on the 200 development dives; confirmation on dives never used (about 577 remain).

**Key variables (operationalized):**
- **Outcome:** exact somersault count per dive, `count_flips(keypoints, 25)` of `core/pose/gap_aware.py` against `ss_no / 2`. An unanswered dive is wrong.
- **Factor:** the pose model. Everything else is held fixed: the same YOLOX-x largest-person box per frame, the same frames, the same counter. Each model's shoulders, hips and head are mapped to the five COCO slots the counter reads.
- **References on the same dives:** arm H (NS-AQA HRNet) and arm C (RTMPose-x, best of four rotations), already stored.
- **Shippable:** code and weights under a licence that allows commercial use, and no non-commercial body model needed at inference. Checked per candidate against the licence files.
- **Diagnostics, no decision weight:** accuracy within half a turn, share of frames with a usable torso, per-frame torso angle against arm H.
- **Parkour readout, no decision weight:** flip count on the 47 gold parkour clips of the November probe, same candidates. These clips were already used and their windows are not solved, so this is a lead only.

**What counts as an answer:**
1. **Selection (exploratory):** every shortlisted candidate runs on the 200 development dives. These numbers are tuned numbers.
2. **Confirmation (pre-registered):** the best shippable candidate runs once on untouched dives, paired with arm H on the same dives. "Yes" if it is within 5 points of arm H; the exact rule, sample and test are fixed in the pre-registration, before any untouched dive is fetched.
3. If no candidate comes within 10 points on the development dives, no confirmation is run and the answer is "no, for the models tried".

**Scope & exclusions:**
- No training or fine-tuning here. That is the follow-up if the answer is no, and it needs the owner's yes on the GPU hours.
- No change to the counter, no twist counting, no new detector or tracker. Each is its own question.
- Models that cannot ship (NS-AQA, models bound to SMPL, non-commercial weights) may run as extra reference points if they are cheap, and are never the selected candidate.
- The 36 blind-queue clips are not touched.
- About one GPU hour per candidate on the 200 development dives, five candidates at most in the first round, behind the GPU guard.

**Known limits:**
- The counter's flight cap and scale band were tuned on arms C and H, so a new skeleton starts with a small handicap.
- Diving is not parkour. A model that passes here still has to be tested on parkour footage with trusted labels, which we do not have in number yet.

**Open questions for prior-work survey:** which models exist and under which licences; which were trained on inverted or acrobatic bodies; which fit a 6 GB card; which datasets could be used later to train on tucked and inverted bodies.
