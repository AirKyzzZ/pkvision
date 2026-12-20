# Results: Opus 5.5 on ten full-size Construct videos (2026-12-20)

**Status: exploratory.** Question, the draw of the clips, my reading of their names and the predictions: `../questions/2026-12-20-opus-on-construct-videos.md`, committed before any clip was read. Videos: Construct, credit Parkour Theory, not in the repository.

## Answer

| | Measured | Predicted |
|---|---|---|
| Exact name | 3 of 10 | 5 |
| Truth among its three names | 4 | 7 |
| Flips | 8 | 9 |
| Twists | 6 | 7 |
| Rotation | 9 | 8 |
| What the trick starts from | 2 of 6 | 5 |

Full-size video does not lift the name: 3 of 10 here, 3 of 12 on the 256 pixel crops. The three found are the three with nothing before the flip: Precision, Triple Back Flip, Triple Side Flip. Every miss is on a move whose name turns on how the obstacle is used or on a twist.

Counts in brackets are flips, then twists.

| Clip | Site name | Opus 5.5 | Start, as read | Confidence |
|---|---|---|---|---|
| c01 | Reverse Vault (0, 1) | Side Vault (0, 0) | vault or obstacle | medium |
| c02 | One-Step 360 Horizontal Wall Run Precision (0, 1) | 360 Precision (0, 1) | flat ground | high |
| c03 | Double Flyaway Catch (2, 0) | Reverse Lache (0.5, 0) | bar | low |
| c04 | Gaet Pimp Full-In Back-Out (2, 1) | Hang Castaway Double Back (2, 0) | wall | low |
| c05 | Two-Step 360 Horizontal Wall Run (0, 1) | Front Flip (1, 0) | flat ground | low |
| c06 | Cast Gainer (1, 0) | Standing Cast Gainer (1, 0) **in its three** | vault or obstacle | high |
| c07 | Kong Gainer Full (1, 1) | Gainer (1, 0) | ledge or drop | medium |
| c08 | Precision (0, 0) | Precision (0, 0) **exact** | other | high |
| c09 | Triple Back Flip (3, 0) | Triple Back Flip (3, 0) **exact** | ledge or drop | medium |
| c10 | Triple Side Flip (3, 0) | Triple Side Flip (3, 0) **exact** | ledge or drop | high |

## What the misses are

- **The contact with the obstacle.** Kong Gainer Full read as a Gainer off a ledge, Gaet Pimp Full-In Back-Out as a castaway from a hang, Reverse Vault as a Side Vault. The flip is seen, the hands are not.
- **Twists.** Missed on c01, c04 and c07, where the twist comes with a vault contact or a flip, and on c05 where the reader took another movement.
- **A bar move seen from above.** Double Flyaway Catch read as half a flip, with low confidence.
- **A clip that is not only the named move.** c05 is a wall run, and the video ends in the first third of a flip that follows it. The reader took the flip. The site cut the video for its reconstruction, not for a judge.
- **The score on what the trick starts from is not usable.** I took the truth from the catalogue's tags, and Cast Gainer is tagged Bar where this athlete casts off a wall. The reader's "vault or obstacle" is at least as right as my truth. It needs the owner's reading.

## Next to the skeleton counter on the same ten scenes

The counter of `2026-12-18-construct-new-scenes-results.md`, run on Parkour Theory's own skeletons of these ten moves, has the twists right on 9 and the flips on 7 (its misses: the tucked side triple, the swing of the flyaway, the tip of the reverse vault). Opus from frames has the twists right on 6 and the flips on 8. This was not planned as a comparison and the skeletons are Parkour Theory's, not ours, but it is the first sign that a skeleton helps exactly where frames fail, the twist, and fails where frames do well.

## Cost and limits

393,096 tokens as the tool reports them, two readers, nine minutes. Ten clips, one reader each, truth read by me from the names. Both readers wrote a small helper to put crops on one sheet, which the skill does not ask for.

Scored with `verdict` and `same` of `scripts/probe_trick_namer.py`. Per clip and raw answers: `2026-12-20-opus-on-construct-videos.json`.
