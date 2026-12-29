# Can Opus 5.6 see that a run failed? (2026-12-23)

**Status: exploratory, truth from the federation.** Committed before any clip is read for this question.

**Why:** in the run test the AI judges almost never reported a missed trick. Falls cost the most in both codes, and the owner has no time to label more. The federation's own result gives a free answer: 14 of the 46 runs of the 2022 Worlds were marked "did not finish".

**Clips:** the 14 unfinished runs and 14 finished ones, drawn with seed 20261226 with the same number of women. Every clip is the last 15 seconds before the final 27 seconds of the video, where the score appears. One unfinished run is shorter, 9 seconds; one finished clip is cut to the same length. So the length of the run is not shown: unfinished runs are shorter, and length alone would give much of the answer. Neutral names, shuffled.

**Readers:** three independent readers, four clips per agent. They say whether the run was completed or failed, when it broke down, and what happened.

**Primary:** right answers of 28 for the majority, against 14 for chance (two-sided binomial test). **Also:** failed runs found, finished runs wrongly called failed, agreement.

**Predictions:** 23 of 28; 11 of 14 failed runs found, 2 finished runs wrongly accused.

**Limits:** the readers may use the walk away and not the fall; some clips stop before the end of the run; the place on the course is a hint, since finished runs end at the far side; the venue screen with its clock is visible at times, and readers are told not to use it.

Credit: FIG, World Gymnastics Channel.

## Results (2026-12-23): no better than chance, on clips cut too early

Majority of three: **15 of 28** (p = 0.85), 2 of 14 failed runs found, 1 finished run accused. Each reader: 14, 16, 15. Predicted 23.

**Why it cannot be read as it is.** The score appears 24 seconds before the end of each video, and the clips stopped at 27. On most missed clips the readers wrote that the athlete was still moving at the last frame, and the pictures after the cut show many of them stopping in those three seconds. That is my error in the design, found only after scoring.

**And the label is not what I took it for.** Several of the 14 did not fall: they stop, drop from a bar or shake their head and walk off. "Did not finish" is often a choice to give up the run, so this measures seeing a run abandoned, not seeing falls.

**The one finished run accused** ends with a flip landed on the back. The readers describe a heavy fall, and the run was scored all the same (execution 5.0 of 15, the second lowest of the 14 finished runs).

## Second try, fixed before it runs

Same 28 runs, same readers' instructions, fresh agents, clips shifted to stop 24.5 seconds before the end, with every last frame checked for a banner. It is a repair, not a fresh test: the answers of the first try are known to me, not to the readers. Predictions: 21 of 28, 9 of 14 failed runs found, 2 accused.

## Results of the second try (2026-12-23): still chance

Majority **16 of 28** (p = 0.57): 3 of 14 failed runs found, 1 finished run accused. Each reader: 16, 15, 15; all three agree on 26 clips. Predicted 21. So the early cut was not the main cause.

- **The label does not mean a visible failure.** On at least four of the missed runs all readers describe clean landings, then crossed arms and a calm walk: the athlete ends the run on purpose. On five others the athlete is still moving at the last frame.
- **What separates the runs is length.** The length of the video alone ranks the 46 runs with an area under the curve of 0.86. A single cut at 72 seconds, chosen after looking, sorts 24 of the 28. The clips were built to hide exactly that.
- **When a fall shows, it is read:** all three readers put the breakdown within a frame of each other on the two failed runs with a fall or a missed last trick, and on the finished run that ends on the back.
- **Conclusion:** this test says nothing on how well falls are seen, and "did not finish" must not be used as a fall label. A run judge needs the clock and the course, not only the last tricks. No third try. Falls need footage where each one is known.
