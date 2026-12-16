# Do the Construct skeletons carry the flip and twist counts their names announce? (2026-12-16)

**Status: exploratory, 24 scenes, 13 of them scored.** The counter, its tests, the names I score against and the predictions are committed before any scene is counted.

**Research question:** when flips, twists and direction are computed by plain geometry from a Construct skeleton, do they equal what the move's name announces on at least 8 of the 10 scored scenes built by the agent?

## Why now

- On 2026-12-16 the owner pointed to Construct (https://construct.parkourtheory.com), Parkour Theory's viewer of 4D reconstructions, and passed on Parkour Theory's permission to download the data with credit.
- Each scene holds a 24-joint skeleton with one pose per frame and the obstacle around it. If the counts can be read off such a skeleton by arithmetic, the skeleton is a good target for what a reader of video should produce, and 24 named scenes become a small check set.
- 18 scenes were built by an agent (GPT-6.3 Astra driving Blender) and 6 were made by hand. Nobody has said how faithful the agent's scenes are.

## Data

- 24 scenes fetched on 2026-12-16: `snapshot.json` (the index, with frame counts, frame rates and who made each scene) and one `scene.glb` per scene. They stay outside the repository. Credit: Parkour Theory.
- Checked before counting, with no count computed: every scene has the same 24 joints, as many poses as announced frames, a trunk of about 0.5 m, and knees that bend forward on every bent frame, so left and right are not swapped.

## The counter

`scripts/probe_construct_rotation.py`, constants frozen in the file.

- **Body axes:** long axis from pelvis to neck; side axis from the left to the right thigh and shoulder joints, made square to the long axis; front is their cross product.
- **Flips:** the angle swept by the long axis around the one fixed axis that explains most of its sweep, signed, summed over the whole clip, in turns. A dive that comes back up cancels out.
- **Twists:** how far the side axis turns around the long axis, measured against that fixed flip axis, from the start to the end of the flip (5 % to 95 % of the sweep, widened by 0.1 s). With less than 0.4 turn of flip, the twist is summed over the whole clip instead.
- **Direction:** at the frame the flip starts, the flip axis is compared with the body: mostly along the side axis is backward or forward by its sign, mostly along the front axis is side. Less than 0.4 turn of flip is none.
- **Rounding:** flips and twists to the nearest half.
- **Tests:** 13 tests on made-up motion with a known answer (double back with two twists, front one and a half, side flip, triple with a half, a twist with no flip, a dive before a flip, a turn on the ground before a flip, a tilted flip, a mirrored skeleton) and on a small scene file written by the test.

Two choices were changed before any scene was counted, both for reasons that do not depend on a count: the direction is read where the flip starts and not an eighth of a turn later (the made-up twisting flips were called side), and the side axis uses the thigh joints (in these files the joints named hip sit on the pelvis centre).

## What is scored

- **Truth:** my own reading of the names, written in `2026-12-16-construct-skeleton-counts-truth.json` before any count. It covers the 12 names I can read without doubt, which is 13 scenes: 3 made by hand, 10 by the agent. It is not a judge's truth. The owner's labels replace it when he gives them.
- **Not scored, shown as measured:** the 11 other scenes, whose names I cannot turn into counts with confidence (Tsukahara entries, Gaet Pimp, Safety Vault, Snapu, Cork Zero, Counter Full-In Back-Out, Castaway Stall, Glitch Gainer, the dive roll).
- One scene holds two performer animations. The first is scored, the second is shown.

## Hypotheses

- H0: fewer than 8 of the 10 scored agent scenes have both the flip and the twist count of their name.
- H1: at least 8 of 10 do.

The 3 scored hand-made scenes are the check on the counter itself: if one of them misses, the miss is examined before anything is said about the agent's scenes.

## Predictions

- Hand-made scenes: flips, twists and direction right on 3 of 3.
- Agent scenes: flips right on 9 of 10, twists on 8, both on 8, direction on 9. So H1, just.
- Cast Gainer counts no twist. The training labels of the first naming run give it 2.5.
- Double Kong Precision counts no flip.
- The second animation of the scene that has two gives the same counts as the first.

## What each outcome changes

- **H1:** the scenes are usable as a small check set for counts, and the skeleton with its obstacle becomes the target format for a reader. The owner is asked to label the 11 unscored scenes, about ten minutes.
- **H0:** the scenes stay an illustration. The misses are listed by kind: a name I misread, a count the geometry defines differently from the name, or a scene that does not do what its name says.

## Limits

- A match says the scene and its name agree. It does not say the scene is faithful to the video.
- The truth is my reading of 12 names.
- 13 scenes. No interval is worth quoting.
- The counter measures the sweep of the trunk. A vault entry, a swing or a roll that turns the trunk counts as rotation, where a name may not count it.
