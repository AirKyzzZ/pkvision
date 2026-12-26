# Are the lists close to the official French marks?

Written before any reader has seen these runs. The official marks were known to the person who wrote this, not to the readers.

**Why.** So far the French score was compared with one judge, who is the author. The French federation publishes the difficulty of each run. A video of the 2025 French championships, made by athletes who were there, shows ten complete or nearly complete senior runs with the name on the venue screen, so each run can be tied to its official mark.

**Runs.** Ten men's runs of 14 June 2025, x1 to x10, five Performance and five Élite, 18 years or older, 18 to 33 seconds. All runs of the video with a readable name, an official mark and at least 18 seconds without a cut. The names stay out of this repository. The list of codes was mixed before the cut.

**Known limits.** The video was cut close to the first trick, so a start may be missing. The results page gives one mark per athlete, and we assume it belongs to the run in the video. The official mark follows the rules of 2024-2025: the five best tricks plus raises for landing place, take-off, distance, shape and links. Our table is the one of 2027 and we add no raises. So a list that is right should still be too low.

**Readers.** The same three readers and settling reader as for the runs w1 to w7 (guide 2adddf576de93c8d, words ccce95eef4577ff7), without the last step on variations. They are told to ignore scores and names in the picture.

**Measures** (scorer sha256 23a8ff08c6278a6a, official marks d594bfac3da41d1f). 1. Average distance between the sum of the five best tricks and the official difficulty, against the average of the nine other runs, which is 6.78 off. 2. Rank correlation, with a permutation test on one side. 3. The same with a line fitted on the nine other runs. 4. Composition: that season it was marked out of 20, so only a line on the five best tricks, fitted on the nine other runs, against the average (1.64 off).

**It holds if** the list as it is comes closer than the average and the rank correlation has p < 0.05.

**Predictions.** List 4.5 off, 3 points too low on average, closer than the average on 7 of 10. Rank correlation 0.75. With the fitted line 4.0 off. Composition 1.3 off.

## Result

Read and scored on 25 December 2026, with the scorer and marks named above. Readers were run two at a time to save memory, nothing else changed. 53 agents, 8.4 million tokens.

**It holds.** The list is 4.97 off the official difficulty, against 6.78 for the average, and closer on 7 of 10 runs. Rank correlation 0.77, p = 0.005.

| Measure | Predicted | Found |
| --- | --- | --- |
| List, points off | 4.5 | 4.97 |
| List, signed | -3 | -4.97 |
| Closer than the average | 7 of 10 | 7 of 10 |
| Rank correlation | 0.75 | 0.77 |
| Line fitted on the other runs, points off | 4.0 | 4.17 |
| Composition, points off (average 1.64) | 1.3 | 1.65 |

- The list is below the official mark on all ten runs, more than predicted. We add no raises, so this was expected, but the test cannot say how much of the gap is raises and how much is missed or misnamed tricks: only totals are published.
- Composition is not shown. The line on difficulty does no better than the average mark.
- One run, x3, is 19.1 off. Its list has three double corks, and we count one. Without this run the list is 3.40 off.

**After opening (exploratory).** The rules of that season leave out a repeated trick only when it is done in the same way. If every repeat counted, the list would be 2.84 off and 2.44 too low, x3 3.5 off, and x10 would go above its official mark. That is an upper bound, not a fair score: on x3 two of the three double corks have the same entry, and all three were settled after the readers disagreed. The rule set of 2027 stays as it is, where the best variation of a trick counts.

The author was not on the panel of this event, so the official marks come from other judges.
