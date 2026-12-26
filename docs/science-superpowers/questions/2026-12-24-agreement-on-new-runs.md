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

24 December, 15:38. All seven runs were read by three readers each, with no failed agent. The files are closed and only their completeness was checked. Start of the sha256: readings 86bace1aae4b4325, facts for composition c5e13cd549347708, sum of the five best 5794cf39a2f3ba7e, line for composition 3776110a06b8fb14 (fitted on the 28 older runs). They are opened after the judge has marked all seven runs. The composition marks (S2m) followed at 15:39: 226add93ebce1572.

## Result

The judge marked the runs on 24 December, 23:34 to 23:46, without seeing any list. The sealed files had the same fingerprints when opened, and the scorer was the committed one.

**One change to the plan.** Run w3 was closed without a trick or a composition mark. It looks like a run of vaults without flips. It is left out here and its answers stay closed, so that its composition can still be marked blind. The rest is six runs.

| Six runs | Result | Predicted |
|---|---|---|
| Tricks found | 29 of 33 (88%, 95% interval 73 to 95), 36 entries | 36 of 40 |
| Names right | 21 of 29 (72%, 54 to 85) | |
| Where all three readers agree | 16 of 19 (84%, 62 to 94) | 90%, then 85% |
| The others | 5 of 10 (50%, 24 to 76) | 50%, then 65% |
| Five best tricks, list alone | 1.65 off (constant 3.14) | 1.6 |
| With the judge's names on the doubtful tricks | 1.60 off | 0.9, then under 0.4 better |

**The test does not pass.** The bar was 85% and p < 0.05; the result is 84% and p = 0.066. The direction is the expected one, and with the twenty older runs it is 85 of 98 (87%, 79 to 92) against 34 of 56 (61%, 48 to 72), p < 0.001. That sum is exploratory, because the older runs gave the idea. Agreement says where a judge should look first. It does not improve the points.

| Composition, six runs | Total off by, out of 9 | A box off by | Predicted total |
|---|---|---|---|
| Line on the five best tricks | 0.67 | 0.28 | 1.1 |
| Agents with the new movement rule and examples (S2m) | 0.75 | 0.31 | 1.2 |
| Mean of the two | 0.71 | 0.29 | 1.0 |
| The judge's average on the 28 older runs | 1.11 | 0.37 | |

Both are closer than the average mark, on runs that neither had seen. Six runs are too few to rank the line and the agents. The agents are exact on three runs and 1.5 off on the three others.

**Looked at afterwards, on all 26 blind runs.**

- All four missed tricks (a gumbi, two kong vaults, a macaco) were seen by the three readers and filed as small moves, the gumbi under another name. Adding the small moves that two readers name to the list makes the points worse: 2.44 off against 2.16.
- On the double cork of w2 two of three readers were right and the settling reader changed it to a triple. Over all runs, following the majority is no better: it wins 5 tricks and loses 7, and the points are 2.65 off.

So neither change is made. No run of this event is left unread.

**Added on 25 December.** The judge confirmed that w3 was left empty on purpose: it has only vaults. Its answers were then opened, and the readers had listed no trick there either.
