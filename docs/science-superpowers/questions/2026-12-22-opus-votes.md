# Is Opus 5.6 better when it reads three times, or when it sees every frame of the flight larger? (2026-12-22)

**Status: exploratory, development.** Committed before any of these readings. The 20 FIG tricks and the 35 Construct clips have been scored before, so nothing here is a fresh test. The strategy picked here is then read on the 40 sealed FIG clips.

**Arms:**
- **R2, R3:** the same sheets and prompt as the first Opus reading (R1), in a new shuffled order under new names, new agents. Votes: the median of R1, R2 and R3.
- **Z:** every frame from 6 before take-off to 6 after landing, 320 pixels instead of 240, up to 72 frames on one to three images. The flight marks come from R1.

**Scores to beat, twists:** R1 is right on 17 of 20 and 31 of 35, 48 of 55 together. The panel of three (Gemini, R1, skeleton) on 50 of 55.

**Predictions, twists on the 55 clips:** R2 and R3 each 46 to 49. Median of three Opus readings 49. Z 50. The panel with Z in place of R1: 51. R1, R2 and R3 agree on 44 clips.

**Choice rule, fixed now:** the arm with the most twists right on the 55 clips goes on. On a tie, the cheaper one. Differences of one or two clips are reported as no difference.
