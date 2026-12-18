# Do the 28 new Construct scenes carry the counts their names announce? (2026-12-18)

**Status: exploratory, an extension of `2026-12-16-construct-skeleton-counts.md` to scenes nobody has counted.** The counter is the one of that page, unchanged since its results. My reading of the new names and the predictions are committed before any new scene is counted.

**Research question:** on the 18 new scenes whose names I can read, built by the agent, do flips and twists both equal what the name announces on at least 14?

## What changed on the site

Construct (https://construct.parkourtheory.com, credit: Parkour Theory) went from 24 to 51 scenes between 2026-12-16 and its index of 2026-12-17. 22 scenes are unchanged, one hand-made scene was renamed, one of the two copies of Back Double Full-In Full-Out is gone, and 28 are new: 27 moves and a second, photoreal version of one of them. 49 scenes now come with their source video in the viewer. The scenes were fetched on 2026-12-18 with the owner's permission to download, relayed by the owner of this project. The videos were not fetched.

The new moves are of a kind the first 24 did not have: thirteen basic moves with no flip (vaults, a precision, a tic tac, wall runs, a roll), and large rotations (triple back and side flips, triple and quadruple flyaways).

Checked before counting, with no count computed: the 29 fetched scenes have the same 24 joints, as many poses as announced frames, a trunk of about 0.5 m and knees that bend forward on every bent frame.

## What is scored

- **Truth:** my reading of 18 names, in `2026-12-18-construct-new-scenes-truth.json`, with the catalogue's description where the name alone was not enough (a Reverse Vault is "a 360 degree rotation over the obstacle": one twist, no flip).
  - no flip, no twist (10): Straddle Vault, Precision, Tic Tac, Thief Vault, Lazy Vault, Dash Vault, Safety Vault, Kong Vault, Speed Vault, Horizontal Wall Run;
  - no flip, one twist (4): Reverse Vault, One-Hand Reverse, Two-Step 360 Horizontal Wall Run, One-Step 360 Horizontal Wall Run Precision;
  - flips (4): Triple Side Flip, Triple Back Flip, Wall Gainer, Gaet Pimp Full-In Back-Out.
- **Shown, not scored:** six bar moves, because the first page showed that the swing adds trunk rotation the name does not count; three names I cannot turn into counts; the roll; and the photoreal version of Straddle Vault, which is the same move as a scored scene. The file lists them with the name's numbers where there are any.

## Hypotheses

- H0: fewer than 14 of the 18 have both the flip and the twist count of their name.
- H1: at least 14 do.

## Predictions

- **No flip, no twist:** 8 of 10. For a move with no flip the counter sums the twist over the whole clip, so a turn on the ground before or after the obstacle can show as half a twist.
- **No flip, one twist:** 2 of 4. The wall runs turn while a foot is on the wall, and I do not know how much of the 360 the scene shows.
- **Flips:** 3 of 4. Wall Gainer sets with a 180 turn off the wall, which may leak into the flip as half a twist, as it did on Wall Gainer Unwind Half.
- **Total 13 of 18, so H0 by one.**
- **Bar moves:** each measures the name's flips plus 0 to half a turn.
- **Shoulder Roll:** counts 1 flip, forward.
- **The photoreal Straddle Vault** gives the same counts as the original.

## What each outcome changes

The 49 scenes with a source video are a candidate test set for a reader of video: the video goes in, and the counts come from the skeleton with nobody labelling. A scene can serve as truth for counts only if its skeleton agrees with its name. This run says for how many of the new scenes that holds, and for which kinds of move the counter's definition has to change first (bar swings, turns on the ground).

## Limits

- The truth is my reading of names. I misread one of twelve on the first page.
- A match says the scene and its name agree, not that the scene is faithful to the video.
- 18 scenes, no interval worth quoting.
