# Does the alarm of the body hold on runs that nobody has judged yet?

**Question.** On known runs, names are right on 86% of flips where the rebuilt body agrees with the counts of the reader and on 62% where it does not. Is this true on new runs?

**Data.** 25 runs of the World Championships of 2022 and 2024 (qualifications, seniors), drawn at random from the 51 that we had never used, at most one per athlete.

**Method.** Everything is frozen: the reader, its instructions, the crop, SAM 3D Body with one orientation, and the counting rule. 20 runs, drawn at random, are pre-labelled and the author corrects the names. 5 stay blind: the author lists the tricks without seeing ours. The page does not show the alarm, so it cannot influence the author. The alarms are saved before the author starts.

**Measures.** On the flips of the 25 runs: names right where the body agrees with both counts, and where it does not. On the 5 blind runs: tricks found and names right, as before.

**Prediction.** 85% right where the body agrees, 67% where it does not; about 30% of the flips are flagged. On the blind runs, names right on 78%.

**Rule.** The alarm is confirmed if the gap is at least 12 points and the exact test of Fisher gives p < 0.05 on the 25 runs together. If not, it is reported as not confirmed.

**Limits.** On the 20 pre-labelled runs the author sees our name first, which can hide errors, in both groups alike. The crop sometimes follows a spectator, and this is not corrected.

## Saved before the author started (28 December, 00:58)

The readers list 172 tricks on the 25 runs, 158 of them flips. All have a body. The body contradicts the counts of the reader on 56 flips (35%).

- Lists of the readers, sha256 `16a0e4ded6ded5f003f35dcffb499229f9f259684786181ae0c16573da6a8ca4`
- Tricks used for the bodies, sha256 `25e8e8a65b14c228223aa0ba3a2d090855ed7adbedd44c4ac516bf356e84a71e`
- Alarms, sha256 `601acc884b83844a066800012b098ba1e0820e96c10c8291f0816ef4a6e4a3a3`

## Result (28 December): the alarm is confirmed

All 25 runs are judged, and the saved files are unchanged. 148 of the 158 flips could be compared with a name of the author; the others are entries of our list with no trick of the author at that moment, on the blind runs.

| Flips | Body agrees | Body disagrees | Gap | p |
|---|---|---|---|---|
| 25 runs (the rule) | 89 of 99, 90% (82 to 94) | 34 of 49, 69% (55 to 80) | 21 points | 0.004 |
| 20 pre-labelled runs | 78 of 84, 93% | 28 of 35, 80% | 13 points | 0.05 |
| 5 blind runs | 11 of 15, 73% | 6 of 14, 43% | 30 points | 0.14 |

- Predicted 85% and 67%. Drawing whole runs again instead of single flips, the gap stays between 6 and 37 points.
- The alarm flags 33% of the flips and holds 15 of the 25 wrong names. Together with the doubt of the readers, it flags 72 of 148 flips and holds 21 of 25.
- It adds to the doubt of the readers: where the readers agree with each other, names are right on 72 of 76 when the body agrees too and on 24 of 32 when it does not (p = 0.006, not planned in advance).

**Blind runs: below the prediction.** Names right on 18 of 31 (58%, 41 to 74), predicted 78%. The author lists 38 tricks and we found 31 (82%). Our list has 10 entries that the author did not note.

**Pre-labelled runs look better than they are.** The author kept our name on 118 of 131 tricks (90%), against 58% when listing alone (p < 0.001). The runs are drawn at random from the same pool, so seeing our name first probably hides errors. Only blind runs measure how good the names are.

**One word explains 5 errors.** Where the author writes palm flip, the list says gaet pimp back flip five times. With both names accepted, blind names are 20 of 31. This is not applied to the scores.

**Limits.** Five blind runs are few. Many corrected names have the same flips and twists as ours, for example webster and side flip, and the body cannot see those errors.

## Second check of the disagreements (28 December, after the result)

The author asked to check the answers again, because some differences are only conventions of naming. All 25 disagreements were compared with the video or with the notes of the readers. This was not planned, and it only looks at disagreements, so it can only raise the scores. The table above stays the result of the plan.

- **One error of our script.** At the end of one blind run it paired the webster of the author with the wrong trick. Our list had the webster. The next trick, a full for the author and an A-twist for us, stays wrong.
- **Four are the same trick in other words:** hanging inward side flip and inward side flip from the ladder; giant 360 and giant with a full turn; castaway back flip from a bar, where only our table row was wrong; ginger and flyaway side regrab, where the author accepts both.
- **Five are palm flip against gaet pimp back flip.** Both hands push on the top of a wall. The French table gives 3.5 and 3.7 points.
- **Five of the 7 moves counted as missed were in our list of small moves:** palm spin, lache, two coffee grinders, macaco. One was the pairing error. The last, a swing 180, was listed only as a bar swing.

| Scoring | Body agrees | Body disagrees | Gap | p | Blind names |
|---|---|---|---|---|---|
| Plan | 89 of 99 | 34 of 49 | 21 | 0.004 | 18 of 31 |
| Pairing corrected | 89 of 99 | 35 of 50 | 20 | 0.004 | 19 of 32 |
| Same trick in other words counts | 89 of 99 | 38 of 50 | 14 | 0.03 | 22 of 32 |
| Palm flip equals gaet pimp | 92 of 99 | 40 of 50 | 13 | 0.03 | 24 of 32 |

The alarm passes its rule in every row, but the gap shrinks to just above the bar of 12 points. The paper must give the range, not only the first row.
