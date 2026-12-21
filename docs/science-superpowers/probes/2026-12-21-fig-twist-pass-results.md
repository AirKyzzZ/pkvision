# Results: a second pass that only counts twists, on the 20 FIG tricks (2026-12-21)

**Status: exploratory.** Question and predictions: `../questions/2026-12-21-fig-twist-pass.md`, committed (`876cd02`) before any cropped clip was sent. Benchmark: `benchmarks/fig_tricks_v1`, strategy `gemini-helium_video+twist-pass`. The footage belongs to the FIG and FISE and is not in the repository.

## Answer

No. With the twist pass Gemini gets the twist right on 12 of 20 tricks, against 14 for its first reading alone.

| Twists right | First reading | With the twist pass |
|---|---|---|
| All 20 | 14 | 12 |
| The 11 tricks with a twist | 5 | 4 |
| The 9 with none | 9 | 8 |
| The 6 the first reading got wrong | 0 | 2 |
| The 14 it got right | 14 | 10 |

Predicted: 2 of the 6 fixed (it fixed 2), 12 of the 14 kept (it kept 10), 14 of 20 in all (12), 1 of the 4 doubles and triples (2). The rule set before the run was 18 of 20 to build on it. It is not met.

## What it fixes and what it breaks

- **Fixed:** the triple cork (0, now 3) and one double cork (1, now 2). Both are seen from the side, and the reply lists each full turn of the torso frame by frame.
- **Still wrong:** the triple full (1, now 0.5), the other double cork (0.5, now 1), the wall cork (0, now 0.5), the raiz full (0.5, now 1.5).
- **Broken:** the full in (1, now 0), two of the three A twists (0.5, now 1 and 0) and the sideflip (0, now 1).
- **The errors now go both ways:** 5 counts too low and 3 too high. The first reading's 6 errors were all too low.
- Every reply wrote the line-per-frame list it was asked for, over the whole flight. The count is then built from which side of the torso faces the camera at take-off, in the air and at landing. A somersault changes that side on its own: the sideflip's turn was counted as a full twist, and the full in's twist was explained as the two flips. This is my reading of the replies, not a measured cause: no frame of these clips has a truth for the side seen.

## What it changes

- Every frame and a closer view are not enough for a video model to count twists from one camera. They help when the twist is the main thing moving, and hurt on plain flips and half twists that were right before.
- The twist count goes to a skeleton, where the counter got 8 of 9 twisting moves on Parkour Theory's own reconstructions. The body-model step is next: skeletons from video, checked against the Construct skeletons.
- The first reading stays the flip and starting-point reader. The combined strategy is on the leaderboard as a measured strategy, not as the one to build on.

## Limits

20 tricks, one reading each, one prompt. The pass was told the flip count of the first reading, right on all 20 here. The athlete was marked by hand on `f01` and `f06` (`athlete_marks.json` beside the answers); on `f01` he is about 40 pixels tall. `f09` was sent first and alone, and its answer was kept. The first call for `f08` came back from the gateway with no reply, no model and no charge; it was sent once more.

## Cost

0.86 dollar for 21 calls to Gemini Helium through OpenRouter, about 4 cents a clip. The crop runs on the Mac in a few seconds a clip.

Per clip: `benchmarks/fig_tricks_v1/results/gemini-helium_video+twist-pass/answers.json`, where `twist_first_pass` is the first reading and `twist_pass` the second reply.
