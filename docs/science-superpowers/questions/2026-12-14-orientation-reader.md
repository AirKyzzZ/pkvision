# Does describing the torso frame by frame read twists better than asking for the count? (2026-12-14)

**Status: smoke test, no decision weight.** Five clips. Design, counting code and predictions are committed before any clip is shown to a reader.

**Research question:** on the owner's five clips, does a Claude reader that describes the torso orientation on 24 frames, with the counts computed by code, get the twist count right more often than a Claude reader that looks at the same clip and answers the count directly?

## Why now

Parkour Theory published 3D skeletons rebuilt from single clips by an agent that drives Blender (GPT-6.3 Astra, 15 to 20 minutes a clip, not released, no accuracy numbers). The part that matters here is the order of operations: the agent commits to a body pose on every frame and the flip and twist counts are computed from that pose track. Every model tested in this project was asked for the count directly, and none reads twists: on the 99 gold clips the best arm found 4 of the 13 twisting clips (`probes/2026-11-26-vlm-gold-exploratory.md`). This test tries the other order with the model the owner uses, without Blender and without a body model.

## Hypotheses

- H0: describing frame by frame gives no more exact twist counts than answering directly.
- H1: it reads both twisting clips within half a twist and invents no twist on the three plain flips.

## Clips and truth

`data/final_clips/`, filmed and named by the owner, copied under neutral names in a shuffled order so a reader never sees a trick name.

| Clip | Flips | Twists | Direction |
|---|---|---|---|
| backflip | 1 | 0 | backward |
| frontflip | 1 | 0 | forward |
| gainer | 1 | 0 | backward |
| back_double_full | 1 | 2 | backward |
| double_cork | 1 | 2 | backward |

The double cork follows the tricking convention, one flip and two twists. The earlier probes kept its counts raw because of that naming conflict; the owner confirms or corrects this row.

## Readers and arms

Readers are Claude agents started fresh in the owner's session (Claude Fable 5.2), with no access to the names, the truth or each other's answers. Two independent readers per arm.

Both arms start the same way, so they look at the same kind of pictures: the reader sees one sheet of 24 evenly spaced frames of the whole clip, picks the trick window and a box around the athlete, and gets 24 crops across that window.

- **D, direct.** From those crops the reader answers flips, twists (halves allowed) and direction.
- **S, described.** From those crops the reader gives three things per frame: the direction of the head from the hips as a clock hour, which side of the torso faces the camera (eight values from chest to back), and whether the head leans towards or away from the camera (five values). A frame it cannot read is left empty. It then sees each crop beside a mannequin drawn in the orientation it described, corrects what does not match, once, and stops. It is told to describe frames and not to name or count the trick.

## Counting, fixed in code

`scripts/probe_orientation_reader.py`, command `count`, tested on made-up tricks seen from the side and from the front (`tests/scripts/test_probe_orientation_reader.py`):

- each frame's three answers become a 3D torso frame;
- flips: the signed angle swept by the spine about its mean rotation axis, rounded to halves;
- twists: the rotation about the spine summed over consecutive frames, rounded to halves;
- direction: forward, backward or side from the rotation made before the body has twisted 45 degrees.

Nothing in it is fitted to these clips. If the code turns out wrong on a real reading, that is reported as a failure of this version, and a corrected version is a new test.

## Predictions, written before any reading

- **D:** flips right on 5 of 5 for both readers. Twists exact on 3 or 4 of 5: the three plain flips right, the double full read by one reader of two, the double cork by neither.
- **S:** flips right on 4 of 5. Twists exact on 3 of 5: one plain flip gets a false half twist from a wrong side reading, the double full comes out between 1.5 and 2.5, the double cork is wrong.
- So the prediction is that S does not beat D here. Low confidence: nothing like S has been run in this project.

## What counts as an answer

- **Worth a larger test** if S meets H1 with both readers. The larger test would be blind and would need the owner's labels, so it would be framed separately.
- **Dropped in this form** if S is no better than D or invents twists on plain flips. A pixel-level skeleton and a video-native model would remain untested.
- Anything in between is reported as it is, with the per-frame readings.

Reported for each reader and clip: the counts, the degrees before rounding, the number of frames read, and whether the two readers agree.

## Limits

- Five clips, two with a twist. This cannot rank anything; it can only say whether the idea deserves a real test.
- The clips are in the public repository and were used in earlier smoke tests. A reader may recognise a common trick from its frames in either arm.
- Gym footage, one athlete, clean background. Parkour Theory clips are harder.
- The counting code is one day old and has only met made-up readings.
- One model, one prompt per arm, no tuning round.

## Cost

Four reader runs on the owner's Claude subscription, no paid API, nothing on the PC. The clips never leave the owner's own tools.
