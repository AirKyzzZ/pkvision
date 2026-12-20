# Results: the two-model chain on 24 Construct videos, a run cut short (2026-12-20)

**Status: exploratory, and incomplete.** Question and predictions: `../questions/2026-12-20-construct-chain-39.md`, committed before any of these clips was read, with the switch to OpenRouter added before the run. Videos: Construct, credit Parkour Theory.

## What ran

`google/gemini-helium` read 24 of the 49 clips. The other 25 came back empty: I had set the reply limit at 8,192 tokens with reasoning on high, the model spent the whole limit thinking, and my script tried each of them three times. The run stopped at its spend cap, 6.16 dollars, of which about 3.70 bought nothing. Opus 5.5 then named the 24 readings from the catalogue.

**The 24 are not a fair sample.** A clip failed when the model thought longest, and the failures hold 8 of the 9 moves that have a twist and 12 of the 19 that have a flip, among the moves I have counts for. What was read is the easier half.

## Scores on what was read

| | Clips | Exact name | Truth in three names | Flips | Twists | Rotation |
|---|---|---|---|---|---|---|
| All read | 24 | 12 | 16 | 17 of 18 | 18 of 18 | 15 of 16 |
| Of the 39 new clips | 20 | 10 | 14 | 13 of 14 | 14 of 14 | 12 of 12 |
| No flip | 11 | 7 | 11 | 11 of 11 | 11 of 11 | 11 of 11 |
| One flip | 2 | 1 | 1 | 2 of 2 | 2 of 2 | 2 of 2 |
| Two flips or more | 5 | 2 | 2 | 4 of 5 | 5 of 5 | 2 of 3 |
| Names I had no count for | 6 | 2 | 2 | 0 of 0 | 0 of 0 | 0 of 0 |

Predicted for the 39: 16 exact names and 20 among three. Read so far: 10 and 14 on 20 clips.

- **Half of the clips read get the site's exact name, and two thirds have it among three.** On moves with no flip the truth is among the three names every time (Dash, Lazy and Thief vaults, Speed and Safety vaults are told apart only by which hand and which leg).
- **Counts are right almost everywhere they can be checked**, but only 1 of the clips read has a twist, so this says nothing yet about twists.
- **Complex moves: 2 exact of 5, and the misses are instructive.** Triple Side Flip was read as a triple front flip. Triple Gaet Pimp and Double Flyaway-In Punch Wall Flip-Out are not in our copy of the catalogue, so the namer could not find them; Gemini saw three flips in both.
- **Three of the 24 site names are missing from our catalogue** (Double Flyaway-In Punch Wall Flip-Out, Standing Double Back, Triple Gaet Pimp). "Standing Double Back" was named Double Back Flip, which is the same move.

## The same model, twice

Four clips were read by Gemini Helium through both routes. The counts are the same on all four and the words nearly so, except the Triple Side Flip: "triple sideflip" through the Antigravity tool, "triple front flip" through OpenRouter. One reading in four changed the rotation, with the same model and the same prompt.

## The clips

| Clip | Site name | Gemini's words | Chain's name |
|---|---|---|---|
| c06 | Cast Gainer | standing kong gainer | Standing Cast Gainer  |
| c08 | Precision | standing precision jump | Precision **exact** |
| c09 | Triple Back Flip | triple backflip off a ledge | Triple Back Flip **exact** |
| c10 | Triple Side Flip | triple front flip | Double Front Flip  |
| c11 | Double Flyaway-In Punch Wall Flip-Out (not in our catalogue) | tucked triple flyaway | Triple Flyaway  |
| c12 | Standing Double Back (not in our catalogue) | standing double backflip | Double Back Flip  |
| c13 | Three-Step Ceiling Wall Flip Two-Step Walkdown | loop-the-loop run | Three-Step Ceiling Wall Flip Two-Step Walkdown **exact** |
| c14 | Horizontal Wall Run | tic tac | Tic Tac in its three |
| c16 | Triple Gaet Pimp (not in our catalogue) | triple kong gainer | Kong Double Gainer  |
| c17 | Triple Safety Vault | double speed vault | Speed Safety  |
| c18 | Straddle Vault | straddle vault | Straddle Vault **exact** |
| c20 | Cork Zero | standing gainer tuck off a drop | Gainer  |
| c23 | Swing Castaway Stall Layout | flyaway tuck | Flyaway  |
| c26 | Safety Vault | speed vault drop | Speed Vault in its three |
| c28 | Shoulder Roll | parkour roll | Shoulder Roll **exact** |
| c32 | Double Kong Precision | Double Kong Precision | Double Kong Precision **exact** |
| c33 | Dash Vault | dash vault | Dash Vault **exact** |
| c34 | Triple Flyaway | triple tuck flyaway | Triple Flyaway **exact** |
| c36 | Lazy Vault | dash vault drop | Dash Vault in its three |
| c37 | Tic Tac | tic-tac to precision | Tic Tac Precision in its three |
| c41 | One-Hand Reverse | one-handed reverse vault | One-Hand Reverse **exact** |
| c43 | Double Gaet Pimp | double palm flip | Double Gaet Pimp **exact** |
| c44 | Kong Vault | kong vault drop | Kong Vault **exact** |
| c46 | Speed Vault | speed vault | Speed Vault **exact** |

Not read (25): Reverse Vault, One-Step 360 Horizontal Wall Run Precision, Double Flyaway Catch, Gaet Pimp Full-In Back-Out, Two-Step 360 Horizontal Wall Run, Kong Gainer Full, Corkscrew Counter Full-In Back-Out, Back Full Snapu, Flyaway Full-In Double Back-Out, Two-Step 360 Horizontal Wall Run Gainer, Slant Kong Gainer, Raiz Twist Dismount, Giant Regrab, Back Double Full-In Full-Out, Cast Gainer Side Vault, Wall Gainer Unwind Half, Gargoyle Gainer Full, Wall Corkscrew-In Arabian Dive Roll-Out, 270 Hurdle Glitch Gainer, Quadruple Flyaway, Wall Gainer, Kovac, Thief Vault, Kong Gainer Precision, EW Gainer.

## What this changes

- The chain is worth finishing: on what it read it is at or above the prediction. But the claim "it recognises complex tricks" is untested, because the complex clips are the ones that failed.
- To finish: a larger reply limit, no automatic retry, about 2 to 3 dollars for the 25 clips.
- The catalogue copy in the repository is older than the site and lacks at least three of these names.

## Cost and limits

Gemini: 6.16 dollars through OpenRouter (cap 6, the owner's limit 7). Namer: 218,187 Claude tokens as the tool reports them, two agents. One reading per clip. The second namer listed the first namer's finished answers by mistake after writing its own; it reports changing nothing afterwards. My count readings come from the names.

Per clip: `2026-12-20-construct-chain-39.json`.
