# Is the median of three readers a better twist count than any one of them? (2026-12-21)

**Status: exploratory, rule frozen here.** Committed before Opus 5.6 or the body model is scored on any Construct clip.

**Where it comes from:** on the 20 FIG tricks, twists right were 14 for Gemini Helium on the video, 15 for the count on the NLF skeleton and 17 for Opus 5.6 on one frame sheet per trick. The median of the three is right on 18. That rule was chosen after seeing those answers, so the FIG tricks cannot test it.

**Rule:** twist = median of (Gemini first reading, Opus 5.6 frame sheet, NLF skeleton count). Flip = median of (Gemini, Opus, Opus), that is Opus unless it gives none. The skeleton is not used for flips.

**Test:** the 35 clips of `benchmarks/construct_v1` with a truth for twists.
- Gemini: the stored readings, 28 of 35 twists, 5 of the 9 with a twist.
- Opus 5.6: same prompt as on the FIG tricks, one image of up to 48 evenly spaced numbered crops of the whole clip, shuffled and unnamed, two agents of 18 and 17 clips.
- Skeleton: same crops, same NLF run, same counting code as the registered FIG count, over the take-off and landing frames Opus writes, widened by 0.04 second. If Opus says no flip, the turn is counted with no somersault axis.

**Predictions:** Opus 27 of 35, skeleton 25, median 30. On the 9 with a twist: Opus 5, skeleton 6, median 7. H0: the median is not above Gemini alone (28).

**Limits:** the truth is Claude's reading of the names, not the owner's. The three readers are not fully independent: the skeleton uses Opus's flight marks. Credit: Parkour Theory.
