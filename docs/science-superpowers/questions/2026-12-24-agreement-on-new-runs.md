# Does agreement between readings tell which names to trust, on new runs?

Written before any reader or judge has seen these runs.

**Why.** On the twenty blind runs, the names on which three readings agree were right on 76 of 81 tricks (94%), the others on 24 of 44. This was found after the results, so it is an idea and not a finding. If it holds, a judge checks one trick in three and keeps the rest.

**Runs.** The last seven usable runs of the 2022 qualification videos, w1 to w7. All seven athletes stopped before the end. Three more last under 20 seconds and are left out. After this no unread run of that event is left.

**Readers.** `read_runs_v6.js` with the guide of 24 December (private notes, sha256 2adddf576de93c8d; words ccce95eef4577ff7). Three readers for each run, then a settling reader for doubtful tricks. This is a new version, so any change in the number of right names mixes new runs with a new method.

**Agreement** means that at least three readers saw the trick and all give the same row of the French table. An empty row never agrees. It is computed before the judge's marks are opened.

**The judge** marks the runs on a page that shows no list, as for the twenty others. The readers' answers stay closed until then.

**Measures.** 1. Share of right names (same row as the judge) with and without agreement, on matched tricks. 2. Points of the five best tricks against the judge: the list alone, and the list with the judge's names on the doubtful tricks only. 3. Composition: the line on the five best tricks fitted on the 28 older runs, the agents with the new movement rule and marked examples (S2m), and the mean of the two.

**It holds if** at least 85% of the agreed names are right and the share is higher than on the others with p < 0.05 (Fisher, one side).

**Predictions.** About 40 tricks by the judge, 36 found. Agreement on 60% of them, 90% right there and 50% elsewhere. Five best tricks 1.6 off for the list and 0.9 with the judge's names on the doubtful ones. Composition: line 1.1, S2m 1.2, mean 1.0.

## Free check, added while the readers work and before any answer is opened

The definition above uses three readers with the same instructions. The 94% came from three readings with different instructions. So the scorer (sha256 b6410115dd5d1481) was run on the twenty older blind runs, with their own three readers.

| 125 tricks, 98 names right on this scorer | Right |
|---|---|
| All three give the same row | 69 of 79 (87%, 95% interval 78 to 93) |
| The others | 29 of 46 (63%, 49 to 75) |

Agreement still separates the two (p = 0.002), but less than the 94% and 55% that started this. The points hardly move: with the judge's names on the doubtful tricks the five best are 2.15 off, against 2.31 for the list. The largest error, 16 points, is a trick on which all three agree and which the judge voids for a crash. So a judge who checks only the doubtful names would not see it.

**New expectation, beside the predictions above, which stay.** Names 85% and 65%. With about 36 tricks the test will then probably miss p < 0.05, so it can support the idea or weaken it but not settle it. The gain in points is under 0.4.

## Answers sealed

24 December, 15:40. All seven runs were read by three readers each, with no failed agent. The files are closed and only their completeness was checked. Start of the sha256: readings 86bace1aae4b4325, facts for composition c5e13cd549347708, sum of the five best 5794cf39a2f3ba7e, line for composition 3776110a06b8fb14 (fitted on the 28 older runs). They are opened after the judge has marked all seven runs. The composition marks (S2m) followed at 15:50: 226add93ebce1572.
