# Do written facts about a run give its composition score?

Written before the readers start (script sha256 1e622f2288b049e2).

**Why.** Readers who look at a run and give the three marks at once do not beat simple answers. Two steps are tried here, so that the look and the judgement can be tested apart.

**Data.** The 28 runs whose three boxes the judge has marked (q1 to q8, s, t, u, v). All were used before, so this is development.

**Step 1, the look.** One Opus 5.6 reader for each run gets the video and the reader's own list of tricks with the five best marked. It writes facts only: how the athlete gets around, each direct link with its kind and time on the ground, how each of the five starts, what is rare, what is repeated. It gives no mark.

**Step 2, the judgement.** The facts are text, so several ways can be compared at low cost:

- S1. An agent gives the three marks from the facts and a new text of the rules. The text joins the regulation with what judges are taught. It stays private.
- S2. S1, and the facts and marks of all the runs of the other sets as examples.
- S3. No agent: a line on counts from the facts (hard links, technical moves, rare moves, repeats) with the total of the five best tricks.

Each run is marked without any run of its own set.

**To beat.** The line on the five best tricks alone: total 0.98 off, a box 0.40. The judge's average: 1.39 and 0.51.

**Predictions.** S1: total 1.25, a box 0.46, too low by about 0.5 in total. S2: total 0.95, a box 0.39. S3: total 0.95. S2 beats the line, but the interval of the gain includes zero. Connections stay the hardest box.

**Fixed after step 1, before any mark was given or any count was compared with a mark.** One agent marks all runs of one set, for S1 and for S2: ten agents, one pass (script sha256 6540a2c2d0957b48). S3 uses one count for each box, added to the five best tricks: technical moves, acrobatic moves and bar swings between the tricks for movement; links without an extra step that make a move harder and are more than a set-up for connections; rare things less repeated things for diversity. All lines, the baseline too, are fitted without the whole set of the run, as for S2 (script sha256 3b4bcad6907cf4a2). After the facts were written, the judge confirmed that rhythm belongs to execution, and the private rules now say so.

## Result

| 28 runs, each marked without its own set | Total off by, out of 9 | A box off by | Gain over the line (95% interval) |
|---|---|---|---|
| The judge's average | 1.54 | 0.60 | -0.53 (-0.92 to -0.13) |
| Line on the five best tricks | 1.02 | 0.38 | |
| S1, rules | 1.43 | 0.52 | -0.41 (-0.81 to -0.01) |
| S2, rules and marked examples | 1.32 | 0.48 | -0.31 (-0.68 to 0.06) |
| S3, line with counts | 1.03 | 0.40 | -0.02 (-0.12 to 0.08) |

**No gain.** S2 was predicted at 0.95 and S3 at 0.95. Marked examples may help a little (1.43 to 1.32), but nothing beats five numbers from the table. The line and the average are a little worse than before (0.98 and 1.39) because they are now fitted without the whole set.

**Seen after the result.** On the eight runs of the 2025 final, S1 is 1.12 points too low and S2 1.44. On the eight runs of set q both are 1.19 too high. The largest gap is in movement: the judge gives 2 to 3 to six of the eight finalists, whose moves between the tricks are ordinary in the facts. So this judge's movement mark follows the difficulty of the tricks, while our text of the rules tells the reader to set the five best aside. This is a guess from the marks, to be checked with the judge. An average of S1 or S2 with the line gives 0.99 and 1.02, no better.

## Second round, written before it runs

The judge was asked if the big tricks push the movement mark up. The answer, relayed on 24 December: they think so. It is a recollection, not a rule. Only the movement paragraph of the private rules changes (sha256 2e437b220d6e4e44): the big tricks now count there as a tendency. Facts, examples, prompts, scoring and the ten agents stay the same. The arms are called S1m and S2m.

The question came from the marks of these same 28 runs, so this round cannot prove anything. It can only show if the new text is worth using on new runs.

**Predictions.** S1m: total 1.25, movement 0.55 (S1 had 1.43 and 0.68). S2m: total 1.10, movement 0.48 (S2 had 1.32 and 0.62). Neither beats the line on the five best tricks (1.02). The finalists of 2025 are still marked too low, by less than one point.

## Result of the second round

The Mac crashed during the first start, before any agent had answered. The ten agents were started again with the same text, two at a time.

| 28 runs | Total off by | Movement off by | Gain over the first round, total (95% interval) |
|---|---|---|---|
| S1, then S1m | 1.43, then 1.41 | 0.68, then 0.55 | 0.02 (-0.14 to 0.18) |
| S2, then S2m | 1.32, then 1.14 | 0.62, then 0.50 | 0.18 (-0.02 to 0.38) |
| Line on the five best tricks | 1.02 | 0.39 | |

**Predictions.** S2m is close to its prediction (1.10 and 0.48). S1m has the predicted movement but not the total (1.25): it now marks the other 20 runs 0.98 points too high. Neither beats the line, as predicted. The eight finalists are still too low, by 0.88 for S1m and 0.81 for S2m (before: 1.12 and 1.44), as predicted.

**What it means.** The sentence works only with marked examples. Then the movement mark follows the five best tricks as the judge's does (correlation 0.73, the judge 0.79, before 0.13). The new text stays for new runs, always with examples. For a score today, the line is still the best that we have. No more rounds on these 28 runs: each one fits them a little more.
