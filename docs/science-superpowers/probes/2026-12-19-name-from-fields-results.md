# Results: a better naming step does not find more names from the same reading (2026-12-19)

**Status: exploratory, a development check.** Question and predictions: `../questions/2026-12-19-name-from-fields.md`, committed before the run. Clips credit: Parkour Theory.

## Answer

Claude Opus 5.5, given only the written readings of the control (no video, no name) and the new naming step, gives the site's exact name on 2 clips of 12 and has it among its three names on 4. The control's own names, from the same readings plus the frames, were 3 and 5. Predicted: 4 and 7. No gain.

| Clip | Site name | Control (Fable 5.2, saw the frames) | Namer (Opus 5.5, reading only) |
|---|---|---|---|
| t13 | Two-Step Wall Double Full | Two-Step Wall Layout  | Two-Step Wall Layout  |
| t14 | Caster Valdez-In Back-Out | Caster Valdez-In Back-Out **exact** | Caster Valdez-In Back-Out **exact** |
| t15 | Double Figure 4 Twist Dismount | Double Figure 4 Twist Dismount **exact** | Double Butterfly Twist  |
| t16 | Double Layout | Back Layout-In Back-Out **in its three** | Back Layout-In Back-Out  |
| t17 | Outside-Hand Pimp Flip | Pimp Flip **in its three** | Pimp Flip **in its three** |
| t18 | 360 Speed 180 Twist | 360 Dive One-Hand Reverse  | One-Hand Reverse Double Alien  |
| t19 | Punch Wall Inward Rudi | Palm Side  | Palm Inward Side  |
| t20 | Trapdoor Wall Double Full | Precision  | Precision  |
| t21 | Double Back Flip | Double Back Flip **exact** | Double Back Flip **exact** |
| t22 | Double Kong Gainer Full | Double Kong  | Double Kong  |
| t23 | Skin The Cat Gainer | Skin The Cat-In Back-Out  | Skin The Cat-In Back-Out **in its three** |
| t24 | Flyaway Double Flash Kick-In Full-Out | Flyaway Spider-Man-In Layout-Out  | Flyaway Spider-Man-In Layout-Out  |

## What it says

- **The reading is the limit, not the naming.** Nine of the twelve names are the same word for word. Where the reading has the twist count wrong (t13, t24), misses how the wall or obstacle is used (t17, t19) or shows no trick (t20, t22), the namer lands where the control did.
- **Seeing the frames still helps the name.** On t15 the control named the dismount exactly; from the fields alone (no flip, two twists) the namer went to a butterfly twist. The control's reading had no field for what the trick starts from.
- **The grammar rule was not enough on t16.** Two laid out flips are `Double Layout` on the site; both the control and the namer chose `Back Layout-In Back-Out`.
- So the next gain has to come from what the reader sees: larger frames, what the trick starts from as its own field, and the twist count.

## Cost and limits

One Opus 5.5 agent, 135,841 tokens as the tool reports them, three minutes: naming from text is about a twentieth of the cost of reading frames. One namer, 12 clips I already knew, so a difference of one name means nothing. The namer first wrote its answers to numbered folders and then copied them to the folder asked for; the content is the same.

Scores: `python3 scripts/probe_trick_namer.py score` on the namer's names joined to the control's counts. Per clip: `2026-12-19-name-from-fields.json`.
