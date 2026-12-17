# Results: neither changed method names more tricks than the control (2026-12-17)

**Status: exploratory.** Question, methods and predictions: `../questions/2026-12-15-trick-namer-round-two.md`, committed before any clip was read, with two additions committed before any answer was scored. Readers: Claude Fable 5.2, one per method. Clips: 12 fresh Parkour Theory clips (credit: Parkour Theory) and 4 of the owner's.

## Answer

H0 holds. Neither the dense reading (D) nor the glossary (G) is 3 exact names or 3 twist counts ahead of the control (K).

| Method | Exact name | Truth in its 3 names | Exact or one step | Twists against the owner | Flips against the owner |
|---|---|---|---|---|---|
| K, control | 3 of 12 | 5 | 4 | 7 of 10 | 9 of 10 |
| D, dense | 3 of 12 | 7 | 6 | 6 of 10 | 9 of 10 |
| G, glossary | 2 of 12 | 5 | 3 | 6 of 10 | 9 of 10 |

Gap to the control: D 0 exact names and 1 twist count fewer, G 1 exact name fewer and 1 twist count fewer. The bar was 3 more.

The page fixed what follows: no method cleared the bar and every method stays at 3 exact names or fewer, so reading frames is not adopted as a way to get the site's exact name. With the first run that makes five readings of twelve clips (two readers then, three methods now), each between 0 and 3 exact names.

What does hold: against the owner's own counts, every method has the flips right on 9 clips of 10. Twists are right on 6 or 7 of 10.

## Against the manifest, and what the owner's labels say about it

| Method | Flips | Twists | Direction (rotation) |
|---|---|---|---|
| K | 6 of 12 | 5 | 7 |
| D | 6 of 12 | 6 | 7 |
| G | 6 of 12 | 7 | 7 |

The manifest is the label file earlier models were trained on. The owner gave counts for 6 of the 12 sampled clips. His twist count differs from the manifest's on 3 of those 6:

- t18: he counts 2 twists and no flip, the manifest half a twist and half a flip;
- t19: he counts 1 twist, the manifest half;
- t21, Double Back Flip: he counts no twist, the manifest 2.

Of the 6 flip counts each method misses against the manifest, 2 are the clips the owner flagged as not showing the trick, 1 is t18 where he sides with the readers, and 3 are on clips he has not labelled (t14, t15, t23). So the manifest columns above measure the labels as much as the readers.

Without the two flagged clips the name scores are unchanged (K 3 exact and 5 in three, D 3 and 7, G 2 and 5, of 10), because no method named either of them. On both, no method counted a flip, which agrees with his flag: the crop does not show the trick.

## Predictions against the measurements

| Prediction | Measured |
|---|---|
| K: exact 2, truth in three names 3 | 3 and 5 |
| D: exact 2, in three 4 | 3 and 7 |
| D twists against the manifest 7, K 5 | 6 and 5 |
| G: exact 3, in three 5 | 2 and 5 |
| H0 holds | H0 holds |
| D ahead of K by 1 or 2 twists against the owner | D behind K by 1. Wrong. |
| The three methods give the same name on 2 of the owner's 4 clips | 2 (o1 and o2) |
| The owner's twist differs from the manifest on 3 or 4 of the twelve | 3, on the 6 he gave counts for |
| D the cheapest per clip, G the dearest | G the cheapest. Wrong. |

## Clip by clip

Counts in brackets are flips, then twists. The owner's names are his own words and carry no score.

| Clip | Site name (manifest flips, twists) | Owner | K | D | G |
|---|---|---|---|---|---|
| t13 | Two-Step Wall Double Full (1, 2) | wall double full (1, 2) | Two-Step Wall Layout (1, 0) | Two-Step Wall Full (1, 1) **in its three** | Two-Step Wall Layout (1, 0) |
| t14 | Caster Valdez-In Back-Out (1, 0) | not labelled | Caster Valdez-In Back-Out (2, 0) **exact** | Macaco-In Back-Out (2, 0) **in its three** | Macaco-In Back-Out (2, 0) **in its three** |
| t15 | Double Figure 4 Twist Dismount (2, 2) | not labelled | Double Figure 4 Twist Dismount (0, 2) **exact** | Figure 4 Twist Dismount (0, 1) **one step** | Double Alien (0, 2) |
| t16 | Double Layout (2, 0) | round off double layout (2, 0) | Back Layout-In Back-Out (2, 0) **in its three** | Double Layout (2, 0) **exact** | Double Layout (2, 0) **exact** |
| t17 | Outside-Hand Pimp Flip (1, 0) | one hand secret (1, 0) | Pimp Flip (1, 0) **in its three** | Pimp Flip (1, 0) **in its three** | Over-Hand Gaet Pimp (1, 0) **in its three** |
| t18 | 360 Speed 180 Twist (0.5, 0.5) | 720 speed vault (0, 2) | 360 Dive One-Hand Reverse (0, 2) | Reverse Hyper (0, 1) | 540 One-Hand Reverse Crescent Kick Vault (0, 1) |
| t19 | Punch Wall Inward Rudi (1, 0.5) | wall side full (1, 1) | Palm Side (1, 0) | Punch Wall Inward Front Half (1, 0.5) | Palm Side (1, 0.5) |
| t20 | Trapdoor Wall Double Full (1, 2) | flagged | Precision (0, 0) | Lache (0, 0) | Front Flip (0, 0) |
| t21 | Double Back Flip (2, 2) | double backflip (2, 0) | Double Back Flip (2, 0) **exact** | Double Back Flip (2, 0) **exact** | Double Back Flip (2, 0) **exact** |
| t22 | Double Kong Gainer Full (2, 1) | flagged | Double Kong (0, 0) | Double Kong (0, 0) | Double Kong (0, 0) |
| t23 | Skin The Cat Gainer (1, 0) | not labelled | Skin The Cat-In Back-Out (2, 0) | Skin The Cat-In Back-Out (2, 0) **in its three** | Skin The Cat-In Back-Out (2, 0) **in its three** |
| t24 | Flyaway Double Flash Kick-In Full-Out (2, 1) | not labelled | Flyaway Spider-Man-In Layout-Out (2, 0) | Flyaway Double Flash Kick-In Full-Out (2, 1) **exact** | Flyaway Layout-In Full-Out (2, 1) |
| o1 | IMG_2537 | gainer (1, 0) | Back Flip (1, 0) | Back Flip (1, 0) | Back Flip (1, 0) |
| o2 | IMG_2882 | scoot double full (1, 2) | Back Double Full (1, 2) | Back Double Full (1, 2) | Back Double Full (1, 2) |
| o3 | IMG_5985 | double cork (1, 2) | Double Corkscrew (1, 2) | Triple Corkscrew (1, 3) | Triple Corkscrew (1, 3) |
| o4 | IMG_8049 | b twist (0, 1) | Webster Half (1, 0.5) | Aerial Twist (1, 1) | Aerial Twist (1, 1) |

## Leads, read after the scores

None of this was committed beforehand, and with one reader per method a difference between methods may be a difference between readers.

- **The exact names fall on different clips.** K has t14, t15 and t21, D has t16, t21 and t24, G has t16 and t21. At least one method is exact on 5 of the 12, and the truth is among some method's three names on 8 of the 12.
- **D puts the truth in its three names on 7 clips against 5.** Two more, under the bar.
- **A double full on a 256 pixel crop is still under-counted.** On t13 the three methods read 0, 1 and 0 twists where the owner and the site say 2.
- **The owner's clips, against his labels.** Flips are right on 3 of 4 and twists on 3 of 4 for each method. The first run's final answers had 3 and 2.
  - IMG_2537: he calls it a gainer and notes a forward jump. All three methods read a standing take-off with no travel and name a Back Flip. The counts match, the travel is what the name turns on.
  - IMG_2882: he notes a scoot entry with one hand on the ground. All three read a round-off. The counts match.
  - IMG_5985: K reads his double cork (2 twists). D and G read 3 twists, as the first run did.
  - IMG_8049: he calls it a b twist, no flip and 1 twist. D and G name Aerial Twist, which the catalogue describes as "A full twisting Aerial", with 1 flip and 1 twist. K names a Webster Half.
- **What the readers wrote about the entry** is in the `prose` block of each clip in the JSON (`takeoff`, and `entry` for D), next to the owner's notes. It carries no score: the skills had no field for entry or travel.

## Cost

| | Tokens as the tool reports them | Fresh input plus output |
|---|---|---|
| Three launches | 3,836,925 (cap 4 million) | 5,935,924, of which 1,625,455 output |
| K, per uninterrupted batch of 4 clips | 290,669 | 584,002 |
| D, per uninterrupted batch of 4 clips | 316,463 | 420,346 |
| G, per uninterrupted batch of 4 clips | 234,116 | 309,115 |

The figure the tool reports is the size each reader's context reached, summed over readers: it matches the sum of peak contexts in the transcripts to within 0.01 %. What the readers processed is about 1.5 times that. The cap was written in the tool's figure.

## Deviations

- **Three launches.** The run was refused twice partway by an account check on the owner's subscription (2026-12-15 and 2026-12-16) and finished on 2026-12-17. 27 agents were started where 12 were planned; 15 were refused, most before reading anything.
- **Two batches were finished by a second reader:** K's fourth (t22 and t23 by one reader, t24 and o4 by another) and G's third (t19 to t21 by one, o3 by another). Three clips half-read when a refusal came (K t13, K t24, G o3) were set aside and read again from scratch.
- **Direction is not compared with the owner's labels.** His file, dated 2026-12-15 14:38, has no rotation answers yet. It has counts for 10 clips, 2 flagged clips and no answer for t14, t15, t23 and t24.

## Found on 2026-12-17, after the scores were published

The glossary method was not tested as designed. Its skill writes the class-limited search as `search --type TAG Flip Twist WORDS...`, and the tool took every word after `--type` for a tag, so that form returned nothing. In the readers' transcripts, 23 of the 31 class-limited searches were in that form and came back empty. Two readers noticed and put the words first (7 searches that worked); the others fell back on the plain search. The list of base moves (`glossary`) worked throughout.

- The numbers above are what was measured and they do not change. The fault is in the tool, not in the scoring.
- G's line is a test of the glossary list followed mostly by a plain search, not of the search limited to a class. "G does not beat K" holds for what ran; it says less about the method as written.
- The skills of K and D do not mention `--type`. One K reader used it on its own, with the words first, which works; no D reader used it. Neither is touched by the fault, and H0 stands on D alone as well.
- The tool is fixed in the same change as this note: words after `--type` that are not tags are searched as words, with a test. The check before the run tested the filter function and not the command as the skill writes it.
- G is not run again: the exact name is no longer the target.

## What this changes

- The site's exact name stops being the target. Two runs and five readings agree on where it sits.
- What a judge needs first is what the readers already get mostly right: the counts. The next reader outputs the entry, the travel, the rotation, the flips and the twists as separate fields, each scored against the owner's labels, and the name is built from those fields.
- The manifest is not a truth for counts: it differs from the owner on 3 twist counts of the 6 he checked.
- Twists remain the weak count, on small crops above all. The skeleton count of `2026-12-16-construct-skeleton-counts-results.md` is the candidate fix.

## Limits

- 12 clips and one reader per method. Gaps of 1 or 2 mean nothing.
- The owner's counts cover 10 clips. Three misses of 10 and four of 10 cannot be told apart.
- Two of the 12 sampled clips do not show the trick.
- The owner's four clips were read in the first run by other agents, and those answers were seen when D and G were written.

## Reproduce

```
python3 scripts/probe_trick_namer.py score --map picked2.json --runs runs --out report.json --labels names_labels_2026-12.json
```

Scored twice with identical output (sha256 of the report `8ac73bb9c69adcb7…`). Scores, each clip, the owner's labels as used and the usage: `2026-12-15-trick-namer-round-two.json`. The 48 raw answers: `2026-12-15-trick-namer-round-two-answers.json`.
