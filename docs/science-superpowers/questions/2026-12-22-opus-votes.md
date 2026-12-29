# Is Opus 5.6 better when it reads three times, or when it sees every frame of the flight larger? (2026-12-22)

**Status: exploratory, development.** Committed before any of these readings. The 20 FIG tricks and the 35 Construct clips have been scored before, so nothing here is a fresh test. The strategy picked here is then read on the 40 sealed FIG clips.

**Arms:**
- **R2, R3:** the same sheets and prompt as the first Opus reading (R1), in a new shuffled order under new names, new agents. Votes: the median of R1, R2 and R3.
- **Z:** every frame from 6 before take-off to 6 after landing, 320 pixels instead of 240, up to 72 frames on one to three images. The flight marks come from R1.

**Scores to beat, twists:** R1 is right on 17 of 20 and 31 of 35, 48 of 55 together. The panel of three (Gemini, R1, skeleton) on 50 of 55.

**Predictions, twists on the 55 clips:** R2 and R3 each 46 to 49. Median of three Opus readings 49. Z 50. The panel with Z in place of R1: 51. R1, R2 and R3 agree on 44 clips.

**Choice rule, fixed now:** the arm with the most twists right on the 55 clips goes on. On a tie, the cheaper one. Differences of one or two clips are reported as no difference.

## Result on the 55 clips, and what goes on (2026-12-22)

| Twists right | FIG (20) | Construct (35) | All (55) | With a twist (20) |
|---|---|---|---|---|
| R1 / R2 / R3 | 17 / 17 / 18 | 31 / 31 / 31 | 48 / 48 / 49 | 16 / 17 / 17 |
| Z, zoomed on the flight | 18 | 31 | 49 | 17 |
| **Median of R1, R2, R3** | 18 | 32 | **50** | 18 |
| Panel of three (Gemini, R1, skeleton) | 18 | 32 | 50 | 18 |

Flips: 54, 53, 53 and 53 of 55 for R1, R2, R3 and Z.

- **Three readings by Opus match the panel.** Gemini and the skeleton add nothing measurable on these clips once Opus reads three times.
- **Zooming in shows no gain here:** it wins 2 clips and loses 1. A gain of about 10 points, or a loss of about 6, is still possible.
- **Agreement says how sure to be.** The three readings give the same twist on 49 clips and are right on 45 of those. On the other 6 clips their median is right on 5.
- On five clips the median is wrong: c21, c24, c42, f03 and f15. On c24 and c42 every reader and the skeleton see some twist where the truth, read from the name, says none.
- One FIG sheet carries a broadcast caption with part of an athlete's name. The three readers that reported it say they did not use it.

Predicted: R2 and R3 46 to 49 (right), median 49 (50), Z 50 (49), panel with Z 51 (49), agreement on 44 clips (49).

**By the choice rule, the median of three Opus readings goes on.** R2 and R3 are read on the 40 sealed FIG clips, same sheets in a new order. The strategy is sealed before it is compared with any label.

## Sealed on the 40 blind clips (2026-12-22, before any label)

R2 and R3 are read on the 40 clips. The file that holds every reader, the panel and the median of three Opus readings has the sha256 `d55c4008cd2e6fe3a6e6042b0c1252038e788d497ee616a9d46e86634eabf925`. It replaces the first sealed file for scoring; the readings of the first file are in it unchanged.

- The three readings give the same twist on 32 of the 40 clips.
- The vote differs from Gemini on 7 clips, from the panel on 4 and from R1 on 2.
- One R2 reader says it used one clip to fill in the missing end of a similar one, so those two readings are not independent.
- Some sheets carry broadcast captions with athlete names. The readers say they did not use them.

**Primary comparison, fixed now:** twists right for the median of three Opus readings against Gemini. Everything else is secondary.
