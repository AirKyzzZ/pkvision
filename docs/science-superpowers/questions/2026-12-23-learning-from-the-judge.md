# Can the judge's quick answers make the run reader better?

**Question.** The reader lists the tricks of a full run and the owner, a current national judge, marks each one right or wrong, with the right name when it is wrong. Do these answers, given back to the reader as words and examples, raise the share of right names on runs it has not read?

**What this is not.** No weights of the language model change, so this is not reinforcement learning. The answers change the page of words, the examples and the way confidence is read. The marked runs also become data for a small model of our own later.

**Batch 1, eight runs (j1 to j8).** Drawn with a fixed seed from the 24 competition runs not used for trick lists before. Other agents read the same videos on 22 December for run difficulty; none of that is shown to these readers. Second method, unchanged, with the page of words of 23 December evening (sha256 e3b637428f72): scoot, trapdoor, coca cola and speed step added, and the example "touchdown raiz cork" removed, since it may have suggested a wrong name.

**Use.** Batch 1 is scored first, as a test of the method as it stands, with the list visible to the judge. Only then is it used to improve the page of words. The next batch comes from the 16 runs left and is scored before it is used. The 57 clips, the 142 naming clips, the 40 blind clips and the reserved clips stay out.

**Predictions for batch 1.** Real tricks 97%, flips 97%, twists 94%, names 78% (75% on the four earlier test runs). Names right at high confidence: 88%.

**Batch 1 was read (23 December, before the judge opened it).** 57 tricks in 8 runs, 43 agreed by the readers and 14 settled by a fourth. sha256 of the merged list: 79badbfc9ed6c492be6db612616b360f8f41160cf8d4374e62a8746c7c9de2cd.

**A leak, found before scoring.** The tool that starts the readers also passed them the owner's last message, which said that there is no touchdown raiz in "the test run" (the owner's own run, not one of these eight), and gave the path of the file with the owner's 57 counts. No reader reported opening that file, and several wrote that they did not. The file is about other clips. The message can have moved one kind of name: all three readers of run j1 mention it for its last trick, which the list calls a raiz. That trick is scored with the others and the score is also printed without it.

**How the judge marks.** One trick at a time, looped, with name, flips and twists shown. "Right" means all three are right. For "wrong" the judge gives the name and both counts, so a wrong name no longer hides a wrong count. "Not a trick" and "cannot tell" are also possible. The confidence of the reader is not shown. Tricks marked "cannot tell" leave the score and their number is printed. A missed trick is counted only on runs that the judge says were watched whole.

### Result of batch 1 (23 December 2026, evening, one judge)

57 tricks listed, 41 marked right, 15 wrong, none "not a trick", 1 "cannot tell" (left out).

| | right | share | 95% interval | predicted |
|---|---|---|---|---|
| Real tricks | 56 of 56 | 100% | 94 to 100 | 97% |
| Flips | 56 of 56 | 100% | 94 to 100 | 97% |
| Twists | 52 of 56 | 93% | 83 to 97 | 94% |
| Names | 41 of 56 | 73% | 60 to 83 | 78% |
| Names at high confidence | 29 of 36 | 81% | 65 to 90 | 88% |
| Names at medium confidence | 12 of 20 | 60% | 39 to 78 | |

Without the last trick of j1, which the leaked message could touch: names 41 of 55 (75%). The judge calls it a butterfly, as one of the three readers did.

**Where the names fail.** A-twist was right on 1 of 5: two were side flips and two were back fulls. Seven of the 15 wrong names were some kind of side flip, called front flip, A-twist, wall gainer or plain side flip. On 9 of the 15 the readers had agreed, so agreement does not protect against this.

**Missed tricks.** The judge added one, a bar 360 regrab in j2. Every run was marked "watched whole", but the times of the saves leave too little time for a full second viewing of every run (25 seconds for the 60 seconds of j6), and the list was in view. We do not report a recall.

**Used from now on.** The page of words now has rules for side flip against A-twist, back full and front flip, and for palm flips, gainers, kroc and butterfly. Batch 1 is development from here. The test of the new page is batch 2.

## Second question: can the reader see the variations that change the value?

**Why.** The table gives the value of the basic form. Both codes ask the judge to raise it for shape, take-off and landing place, height, distance, twist timing, extras and links, and to lower it for faults. No code gives the amount of a raise.

**First pass, development, on batch 1.** One reader per run gets the judge's names and describes each trick with one list of fields from the two codes. The judge then corrects the fields that matter and says whether the trick is worth more than its row, and by how much. There is no bar yet: the aim is to find which fields can be read and which ones the judge uses.

**Predictions.** Share of tricks where the judge keeps the reader's answer: shape 80%, take-off place 95%, landing place 90%, higher or lower 90%, twist timing 60%, link before or after 85%.

## Batch 2, eight runs (q1 to q8), fixed before reading

Drawn with a fixed seed from the 16 finished runs left. Same three readers and settling reader as batch 1. The only change for names is the page of words, now with the rules learned from batch 1 (sha256 eba62f8ebb7a). A further reader per run describes the variations (page sha256 9bfc373b4a30). The judge marks names, flips and twists as in batch 1, on the same kind of page, then the variations.

**Main comparison.** Share of right names, batch 2 against batch 1 (41 of 56). The runs differ, so this is two groups and not a paired test; with about 55 tricks each, only a jump to about 90% could be shown. We look mostly at one planned detail: names of side flips, A-twists, back fulls and front flips together, where batch 1 went wrong.

**Predictions.** Names 80%, flips 98%, twists 94%, real 98%. A-twist right in at least half of its uses.

**After this** 8 finished runs are left, and 14 runs that the panel scored as not finished, which are kept to test falls.

### Result of the variations on batch 1 (23 December 2026, one judge, development)

The judge went through all 58 tricks (57 listed and the missed one) on the French scale in 6.5 minutes. 51 have a row in the French grid and got points. The other 7 were left without a value: hip circle, bar 360 regrab, front hip circle, the back flip from the bar, 360 dive roll, swing side flip and the back flip with a hidden start.

**Fields.** The judge changed one field in 58 tricks: a flyaway that the reader called an open tuck is a layout. Every other field was left as proposed, and 7 tricks kept a field marked "unclear". The page did not ask for a yes on each field, so a field left alone is not a field checked. We do not report an accuracy per field, and the predictions above stay open.

**Points.** 41 tricks got the value of the table, 10 were raised (6 by 0.2, 3 by 0.3, 1 by 0.5) and none was lowered. The largest raise is a side flip over a rail.

**What goes with a raise (exploratory).** A trick that lands on top of a block was raised on 7 of 11, any other on 3 of 40 (Fisher, p = 0.0003, best of seven splits tried). The six other splits, take-off from a block, landing lower, distance, shape, twist and table value, show nothing. This agrees with the French text: a landing on the ground is not raised.

### Draft rule for raises, fixed before the judge marks batch 2

French scale. Add 0.2 when the trick lands on top of a block, a narrow ledge or a rail. Add nothing otherwise. The landing is the one the reader gives.

It is compared with "always the table value" on the tricks of batch 2 that have a row: how often each says rightly whether the judge raises, and the mean error in points. **Prediction:** the rule is right on raised or not for 80%, and "never raised" for 78%, so we do not expect to show a difference with one batch.

**Change to the page.** On a random third of the tricks, drawn before the judge opens the page, shape and landing start empty and the judge fills them. Only those tricks give an accuracy for these two fields.

**Batch 2 was read (23 December, before the judge opened it).** 64 tricks in 8 runs, 48 agreed and 16 settled. sha256 of the list with variations: e5e071b017d1c92f82f20fae814bbdd1e02c0848621a5aa233a3bbdd117b656e. The notes of the readers mention no message of the owner. Shape and landing start empty on 21 tricks, drawn with a fixed seed.

## Third question: what does the reader miss, and does the list on screen steer the judge?

**Why.** In every check of whole runs so far the judge saw the AI list first. So missed tricks were never measured, and the names may lean towards the list. This is the weakest point of the results on whole runs.

**Plan.** Four runs (s1 to s4), drawn with a fixed seed from the 8 finished runs left. The judge watches each run without any list, marks each trick, names it, gives flips, twists, a raise and the landing, and may score the whole run on the French sheet. The reader (same method and pages as batch 2) lists the same four runs apart, and nobody opens its list before the judge has finished all four.

**Matching.** A trick of the judge and one of the reader match when their times are within 1.5 seconds, one to one, nearest first. Moves that the reader put among the small moves are counted apart: seen, but not listed as tricks.

**Measures.** Recall: tricks of the judge that the reader lists. Precision: tricks of the reader that the judge marks. On matched tricks: same flips, same twists, same name. Two names are the same when they point to the same row of the French or the FIG table, or when the judge says so afterwards, printed apart.

**Predictions.** Recall 88%, precision 90%, flips 95%, twists 90%, names 65%, lower than with the list on screen.

**Use.** These four runs are not used to change the pages of words before they are scored.

**Change before any answer (23 December, late).** The owner chose the order of work: difficulty in both codes and the French composition first, execution later. The answer files held nothing for batch 2 or for the four runs when this was written. So on the four runs the judge gives, for each trick, the name, flips, twists, points added or taken off and the reasons, then the composition. Landing quality and the rest of the execution sheet are gone. Batch 2 gets the three composition boxes at the end of each run.

## Fourth question: how close is the difficulty score of a whole run?

**French code, the four blind runs.** Five best tricks plus raises, from the reader's list and from the judge's marks, both through the same scorer. Prediction: mean error 1.5 points or less over the five tricks, and smaller than giving every run the mean of the judge's four scores.

**Two rules for raises, fixed before batch 2 is marked.** v1 is the draft above. v2 uses the sizes given to judges in training: more for a rail or a narrow ledge, for a hard take-off, for a held body shape and for a hard link, less for tilt and missing twist. sha256 of the file with both rules: f69dba0c6d9f8ca869a4b205ac02943d03785bdb55cd3c1d6c4df87994f13620. On batch 1 (51 tricks, used to build v1) the mean error is 0.051 for never raising, 0.039 for v1 and 0.059 for v2. Neither rule was changed after that. Prediction on batch 2: v1 stays ahead of v2, and neither beats never raising by more than 0.03.

**FIG code.** No judge is needed there: the official panel scores exist. A first look at the 8 runs of batch 1, with the names corrected by the judge and no raise at all: the three best tricks are 1.31 points from the panel on average, against 2.44 for a constant. The widest gap (4.5) is a run with tricks missing from our table. This is exploratory, on 8 runs from 2022 scored with the 2026 table.

**Composition.** Two readers give the three boxes on batch 2 and on the four blind runs, from the pictures and the text of the French code, each with three runs side by side. Their marks are averaged and rounded to a half point. Prediction: within half a point of the judge on 65% of the 36 boxes, against 60% for always answering 1.5. sha256 of the text they get: bbf990ef1554281d9442d55112956a60bcf2a8181d44df9f58223ad8161df603.

**The composition marks are in and unread.** 8 readings, two for each of the 12 runs. sha256 of the file: 06d65fc4c239d99ff2090cca1866e9de5186a974627f805263b19791f873a851.

**The four blind runs are read.** sha256 of the reader's raw output: c4e6fac38f0451cbe1d38d81c917067b2254e97b5280732c80b360f31fd7ee13. The end-of-run message showed the assistant that runs the study the start of the output for s1; none of it was passed on to the judge.

## Results: batch 2 and the four blind runs (23 December, all marks given)

sha256 of the judge's marks, with the address and time of each trick: f4db9a7dd6a5fdfb2c3577c35a5a535b62a256a5e13bcd08506d7ac80f3d97b0. The sealed files were opened after the last mark and matched their fingerprints.

**Batch 2, list on screen: 63 judged tricks in 8 runs, one more "cannot tell".**

| | right | predicted |
|---|---|---|
| real | 62 of 63 (98%) | 98% |
| flips | 62 of 62 | 98% |
| twists | 57 of 62 (92%, 82 to 97) | 94% |
| names | 45 of 62 (73%, 60 to 82) | 80% |

The names did not improve on batch 1 (73%), so the word page written from it brought no visible gain. The one false entry is a back full listed twice, a fault of our merging step. High confidence names are right on 33 of 36, medium on 12 of 23, low on 0 of 3.

**Four runs judged without the list.** The judge marked 35 tricks, the reader listed 33, and 30 match. Recall is 30 of 35 (86%, 71 to 94; predicted 88%), precision 30 of 33 (91%, 76 to 97; predicted 90%). The five others (coffee grinder, two gumbis, a palm touch 180 roll, a macaco) all have a small move of the reader at the same time, some under another name. The three extra entries are a round-off back handspring that the judge counted as the entry of the next flip, a bar circle and a wall spin.

On the 30 matched tricks the name is the same on 24 (80%, 63 to 90; predicted 65%). Two more may be the same: "inward side" against "wall inward side flip", and a layout against a tuck after the same entry. These need the judge. Where the judge gave both counts (23 tricks), flips agree on 21 and twists on 20. The two flips and two of the twists are a wall spin and an aerial, which the judge writes as 0 flips and a turn.

So the list on screen did not raise the names: 80% without it, 73% with it, on different runs. It did steer two other things. The judge added no missed trick on the 8 runs with a list, but wrote down 5 small moves on the 4 runs without one. Fields filled in by the reader were kept on 41 of 42 landings and 42 of 42 shapes, while fields left empty agree on 17 of 21 and 13 of 21. **Prefilled fields are not evidence.**

**French difficulty of a run (five best tricks).** On the four blind runs the reader is 0.58 points from the judge with table values only, against 3.88 for the mean of the judge's four scores, and closer on 4 of 4. Predicted: 1.5 or less. With the raise rules: 0.53 (v1) and 0.42 (v2). On the 8 runs of batch 2, where the judge had seen the list, it is 1.39 against 4.19. One run makes most of that error (5.6 points): a gaet pimp back flip read as a sitting dash gainer, 3.7 against 8.3, and a gainer 360 read as a 540 gyro. Rows for names outside the table were chosen by us, for example "gumbi" as "Sitting gumbi". Four runs are few.

**Raises.** The judge raised 11 of 58 tricks and lowered none. From the reader's own fields the mean error is 0.071 for never raising, 0.074 for v1 and 0.079 for v2. Neither rule helps. v1 stays ahead of v2, as predicted. From the judge's fields v1 gets 0.060.

**FIG difficulty against the 2022 panel, table values only.** On the 12 runs the reader is 2.26 points off and the judge's own names are 2.31 off, against 2.40 for a constant. Better reading would not close this gap: the 2026 table without raises does not give the scores of a 2022 panel. The 1.31 on batch 1 did not hold.

**Composition fails.** The reader is within half a point on 12 of 36 boxes (predicted 65%), against 15 for always 1.5 and 26 for always 0.5, a value picked afterwards. It is 0.92 too generous on average, most of all on links and diversity. The two readers agree with each other and not with the judge, so more readers will not help. The words of the code are not enough: the reader needs runs already marked by a judge.

**Answers of the judge after the results.**
- "Wall tunnel" is the "Tunnel side flip" row (3.4). With it, the French total on the four blind runs is 0.65 points off instead of 0.58, constant 3.95. This is the number we now use. v1 gives 0.60 and v2 0.50.
- "Inward side" means the trick without a wall entry, probably with the same points. The reader's "wall inward side flip" has the wrong entry, so names stay at 24 of 30.
- The judge does not write down every small move and finds the reader's entries for them right. The three extra entries are thus real moves, not inventions; the judge said this of the small moves in general, after seeing the count. Precision against the judge's own list stays at 30 of 33.
- A tucked back and a layout back are one trick, a back flip. The layout earns a small raise on the 3 points. The regulations print the opposite example, so `docs/rulesets.md` gives both. The reader never sends a body shape as a second trick, so no score changes.

## Fifth question: do marked examples teach the reader the composition score?

**Why.** From the text of the code alone the reader was 0.92 too generous a box.

**Plan.** The 12 marked runs in four groups of three. Two readers per group get the written accounts of the nine other runs with the judge's marks, and the accounts of the three runs without marks. Text only, no pictures. The two marks are averaged and rounded to a half point. sha256 of the four texts: fb908593df74e64e4a05765bf3d78d8cb728bbd32d4e18c44b943ed637404ff8.

**Bar.** For each box, the mean of the judge's marks on the 11 other runs: 29 of 36 within half a point, mean error 0.50. This is much harder to beat than always 1.5.

**Prediction.** Mean error 0.45 and 30 of 36 within half a point. These runs are now for development: a gain here must be confirmed on runs not yet marked.

**Result: the examples fix the scale, not yet the ranking of runs.** 29 of 36 boxes within half a point, the same as the bar (predicted 30). 13 boxes are exact against 7. Mean error 0.43 against 0.50 (predicted 0.45), down from 1.00 with the text alone. On the total out of 9 the error is 1.21 against 1.33, closer on 6 runs and further on 5: no gain is shown.

| box | with examples | mean of the other runs |
|---|---|---|
| movement | 0.42 | 0.54 |
| connections | 0.54 | 0.38 |
| diversity | 0.33 | 0.58 |

Links are the weak box: the reader is worse than the mean there. The accounts list 3 to 6 links on runs where the judge gives 0. On s3 the judge gives 1.5 for links and the reader 0. What the judge counts as a link is the next thing to ask.

## Sixth question: does the judge's own meaning of a link repair the links box?

**What the judge said (24 December).** A link is like a combo: two tricks purely connected, with no extra step and no waiting. The 1.5 on s3 was for a run with few extra steps and a punchy, fast rhythm.

**Plan.** One reader per run looks at the time between each pair of moves and writes down the extra steps, the waiting time and whether the two are purely connected. Then the test with nine marked examples is run again for the links box only, in the same four groups, two readers each, with these new accounts and the judge's meaning added to the rule. sha256 of the rule: ef49706de31af6185d83ebf2bcd3b6a0b049974ab76a62a4c18f8edb18744a95.

**Reading.** The judge explained s3, so s3 is left out of the main figure: 11 runs. On these the reader with the old accounts and the judge's average are printed next to it. These are development runs.

**Prediction.** Mean error 0.35 on the 11 runs, below both. As a check without any reader, a straight line from the number of pure links, fitted on the other runs, does no better than the average.

**Result: better, and still close to the average.** On the 11 runs without s3:

| links box | mean error | exact | within half a point |
|---|---|---|---|
| new accounts | 0.27 | 6 | 10 of 11 |
| old accounts | 0.45 | 3 | 9 of 11 |
| the judge's average on the other runs | 0.32 | 4 | 11 of 11 |
| line on the number of pure links | 0.32 | 4 | 11 of 11 |

Predicted 0.35. Against the average it is closer on 4 runs and further on 3, so a gain is not shown. With s3 the errors are 0.33 and 0.38. s3 stays wrong: 0.5 against the judge's 1.5. The reader counted only 3 pure links and 42 extra steps there, but also the shortest waiting time of the 12 runs, which may be the rhythm the judge felt. One sentence of the rule given to the readers, that a usual pair or a set-up is not a link by itself, was our reading of the marks and not the judge's words.

Taking the new links box with the earlier movement and diversity boxes, the mean error on all 36 boxes is 0.36, against 0.50 for the average. This mix was chosen after seeing the results.

## Seventh question: does the whole difficulty score hold on four new runs?

**Runs.** The last four finished runs (t1 to t4, shown as Runs 21 to 24). Nobody has read or judged them.

**Judge.** The same page as for s1 to s4, without any list: name, points added or taken off with the reason, and the three composition boxes.

**Reader.** The same method with the word page after batch 2 (sha256 63e2d2de7e1497963340afcb915f410613f0f675bb181c38413e5c3055efd393) and without double listing (script sha256 6e43a085bd71a85dd7fea00c22786675dc9aa16e71ae12a845c33f66c1cbed8d). Composition: accounts of the run and of what happens between the moves, then two readers with all 12 marked runs as examples. Everything is sealed before the judge's marks are opened.

**Matching and scores** as for s1 to s4. Raises: never raising stays the main figure, v1 and v2 are printed next to it.

**Predictions.** Recall 86%, same name on 78%, French five best 1.0 point off or less and closer than the mean of the judge's four totals, composition 0.40 a box against 0.50 for the judge's average on the 12 earlier runs.

**The four new runs are read and sealed.** sha256 of the raw output: a644bd3030fb6e150848190f525b7541320b70869fb6acf45b7121025bf30833. This time the end message did not show the list. sha256 of the marked examples for composition: 3cf1841bd6d7f691a982e3248c170cade82b6932230abc7e600c85876d65e530.

**The composition marks of the four new runs are sealed too.** sha256: 9622a60a6cdf6ff87a70452a43e11acdb57a2f24f1b86062714e55edfcf16f93. The judge had begun to mark by then; the marks were not opened.

**Result on t1 to t4: tricks and names hold, the total is worse than predicted, composition shows no gain.** The judge marked all four before the sealed files were opened (24 December, 00:16).

| | four new runs | predicted | all eight blind runs |
|---|---|---|---|
| tricks of the judge that the reader lists | 28 of 33 (85%, 69 to 93) | 86% | 58 of 68 (85%, 75 to 92) |
| entries matched | 28 of 30 | none | 58 of 63 (92%) |
| same name | 23 of 28 (82%, 64 to 92) | 78% | 47 of 58 (81%, 69 to 89) |
| French five best, mean error | 1.42 | 1.0 or less | 1.04 |
| mean of the judge's totals | 4.00 | | 3.97 |
| with raises v1 / v2 | 1.42 / 1.35 | | 1.01 / 0.92 |
| composition, mean error a box | 0.46 | 0.40 | |
| the judge's average on the 12 earlier runs | 0.42 | 0.50 | |

- **Misses.** Three coffee grinders, one palm spin and one lache. The reader has all five among its small moves.
- **French total.** Errors of -0.6, +3.0, +1.6 and +0.5. On t2 the judge wrote a round-off double back that failed on the neck. All three list readers saw one flip. A later reader of the variations saw a second flip begun and the athlete end on the back, but the method does not use that note. Here the judge gets no points for the trick, because no row was matched. Our reading of the French code says a fallen trick keeps its value: then the double back flip is worth 8.6, the error on t2 is 5.6, the mean of the four is 2.08 and of the eight 1.36. This is a question for the judge.
- **Names that differ.** Palm spin against wall spin, inward side against A-twist, inward side against Raiden, cheat gainer (2.8) against loser side flip (4.8), and the double back.
- **Set after opening.** "Flyaway 360" was linked to the row Swing gainer 360, as "flyaway" already was. Without this link the names are 22 of 28 and the mean error 1.43.
- **Composition.** The movement box is the weak one: 0.75 against 0.50 for the average. Links 0.38 against 0.25, diversity 0.25 against 0.50. The gain seen on the 12 development runs does not hold.
- **FIG.** Table values only, against the 2022 panel: 2.38 for the reader and for the judge's names, constant 2.25. On all 16 runs 2.29, 2.33 and 2.37.
- **Raises.** The judge raised 3 of 33 tricks, by 0.2, 0.3 and 0.2, all for body shape.

**Answers of the judge on t1 to t4 (24 December, after the results).**

- A trick that loses more than 5 points in safety does not count. The double back of t2 ended on the neck without the feet first, which costs 30 points in the French code. So it gives nothing, as in the main figures above, and 1.42 and 1.04 stand. The French mode of the scorer now applies this limit. A heavy fall after the feet costs exactly 5 and keeps the trick.
- The trick of t3 at 49 s is a Nike cheat gainer, a cheat gainer where the athlete grabs the heel. The reader's loser side flip is wrong. The reader of the variations had seen the hand on the foot.
- The judge now thinks the two marks of 2 for movement (t2 and t3) were too high. This was said after seeing the reader's marks, so the marks stay as they were given and the composition result does not change. It does show that one judge's marks move. How much the judge agrees with their own earlier marks is not measured, and no reader can be shown to do better than that.

The word page now has the Nike cheat gainer, the inward side flip from a ladder and the failed double. The version used on t1 to t4 is kept.

## Eighth question: does the reader see which trick crashed?

**Why.** A trick that costs more than 5 safety points gives nothing, and until now the reader's total never drops a trick. All runs so far were finished runs.

**Runs.** Fourteen runs of the same event are listed as not finished, and nobody has used them. Three of them last under 20 seconds and are left out. Four of the other eleven are drawn with seed 20261230 (u1 to u4, shown as Runs 25 to 28).

**Judge.** The same page, without any list, plus one button on each trick: crashed, does not count.

**Reader.** The method of t1 to t4 with the new word page (sha256 6dcb5fa7927ddd4345ba3813739aeb03bd94b2259dc03e83197985b1441eabd5) and one more field in the description of each trick: how the landing ended (script sha256 29615f50e6e287de8a45178a2d35f9688e2bb41bb4e054e16772c44d5169c31e). A trick marked "crashed without the feet first" gives no points. The output is sealed before the judge's marks are opened.

**Measures.** Crashed tricks of the judge that the reader marks as crashed, and good tricks that it marks as crashed. Then recall, names and the French five best as before, with and without the crash rule.

**Predictions.** Recall 85%, names 80%. The reader finds at least three quarters of the crashed tricks and wrongly voids at most one trick. The French total is 1.5 points off or less with the crash rule, and closer than without it. Four runs hold few crashes, so this can show a failure but not a firm rate.

**The four crash runs are read and sealed.** sha256 of the raw output: 4dafbdc1b4e66eb393118554393e8b1c46c1c26ed2ee5c0521b921e5f4dadd73.

**Result: the crash question stays open, because these runs hold no crash.** We took "not finished" to mean a crash. That was our mistake. The ends of the full videos show all four athletes stopping on their feet, and the judge marked no trick as crashed. The reader marked none either and called two hidden landings unclear. So it voided no good trick, and nothing is known about finding a crash.

The four runs still count as a blind test of the list (marks finished 24 December, 00:47, before the sealed file was opened).

| | u1 to u4 | predicted | all twelve blind runs |
|---|---|---|---|
| tricks of the judge that the reader lists | 20 of 20 (84 to 100%) | 85% | 78 of 88 (89%, 80 to 94) |
| entries matched | 20 of 23 | | 78 of 86 (91%) |
| same name, links fixed before | 13 of 20 (65%, 43 to 82) | 80% | 60 of 78 (77%) |
| French five best, links fixed before | 4.45 | 1.5 or less | 2.17 |
| mean of the judge's totals | 3.20 | | 4.01 |
| names with "swing full in back out" linked | 14 of 20 | | 61 of 78 |
| French five best with that link | 2.42 | | 1.50 |
| mean of the judge's totals with that link | 3.52 | | 3.98 |

- **The full-in.** The judge wrote "swing full in back out" and the reader a double flyaway with a full twist in the first flip, row Swing double gainer 360 (10.1). They look like the same trick, but the link was made after opening, so both figures are given until the judge confirms.
- **Run u4** is 6.6 points off. The reader counts a giant from handstand to handstand (5.2) that all three readers saw at 33 s and the judge did not list. "Swing 360" has no row. If the giant counts, the error is 1.4.
- **Other names that differ.** Wall flip against back flip (half hidden), wall spin against palm side flip, palm spin against wall spin, wall spin against reverse wall spin, side flip against back flip.
- **Raises.** The judge raised 3 of 20 tricks, by 0.5, 1.0 and 0.2. The two larger ones are for the landing place.

**Answers of the judge on u1 to u4 (24 December, after the results).**

- "Swing full in back out" is the row Swing double gainer 360, and "swing 360" is a rail flare. With these two names explained, the names are 15 of 20 and the French error 2.02 (mean of the judge's totals 3.12). On the twelve blind runs: names 62 of 78, error 1.37 against 3.87, closer on 11. This is the figure used in the paper, with 2.17 given beside it.
- The giant at 33 s in u4 was seen and not written down. The reader was right. With it the error is 0.82 on the four runs (mean of the judge's totals 1.96) and 0.97 on the twelve (3.51). It is given apart, because the judge added it after hearing the reader's list.
- For a real crash the judge names a run of the World Cup in Amsterdam, 2025.

## Ninth question: a World Cup final of 2025, with crashes and official scores

**Why.** Two things are still open. No blind run so far held a crash, so nobody knows if the reader drops a crashed trick. And our FIG figures compare a 2026 table with a panel of 2022, which gives no useful answer. The men's freestyle final in Amsterdam (17 May 2025) helps with both: the judge says one run holds a real crash, and the difficulty score of every run is public.

**Runs.** All eight finalists, none left out, in a shuffled order (seed 20261231), shown as Runs 29 to 36 and coded v1 to v8. Each video stops before the athlete's own score appears. The screen on the wall shows the totals of athletes who went before. The readers are told to ignore screens. They get no name and are not told that a run holds a crash.

**Judge.** The page of the eighth question, without any list, with the button "crashed, does not count".

**Reader.** The script of the eighth question, unchanged (sha256 29615f50e6e287de8a45178a2d35f9688e2bb41bb4e054e16772c44d5169c31e), with the same word page (6dcb5fa7927ddd4345ba3813739aeb03bd94b2259dc03e83197985b1441eabd5). The output is sealed before the judge's marks are opened.

**What we already know.** The official scores were read before this test was written, by the person and the assistant who run it, not by the readers. The judge knows that one athlete crashed and may remember the event.

**Measures.**

1. Crashed tricks of the judge that the reader marks "crashed without the feet first", and good tricks that it marks so.
2. Recall, names and the French five best, as before, with and without the crash rule.
3. FIG: the three best tricks from the 2026 table, two at most in a category, no bonus, against the official D. Given for the reader and for the judge's names, with and without the crash rule. The constant is the mean of the eight official scores, 2.13 points off.

Composition is marked by the judge and kept for later. It is not tested here.

**Predictions.** Recall 85%, names 75%. The reader finds at least three quarters of the crashed tricks and wrongly voids at most one good trick. The French total is 1.5 points off or less, and closer with the crash rule than without. FIG is 2.0 points off or less for the reader, better than the constant. Eight runs from one event are a small sample, and links found after opening will be reported apart.

**The eight runs are read and sealed.** sha256 of the raw output: v1 to v4 9518bcd9b87c073d46ec30680b927adb780a1fc27a17f059479b8f7ec4517b51, v5 to v8 1362156a363fb79d7f0b2ac87321ece6a89a16de2fa418f8148fc6d5bf3fc847. The scoring scripts were written before any answer was opened: b166630c0d88117fd399f46ba9c23762d0d0589b4293eca7749bbd29c7554a4a  score_v.py f895e725b1bca68531c504f4ee37727d188f4089ff03327890f4a5559647f5bb  score_totals_v.py

**Result of the ninth question (marks finished 24 December, 12:14, before the sealed files were opened).**

| | v1 to v8 | predicted |
|---|---|---|
| tricks of the judge that the reader lists | 47 of 49 (96%) | 85% |
| entries matched | 47 of 49 | |
| same name, links fixed before | 34 of 47 (72%) | 75% |
| crashed tricks marked "crashed without the feet first" | 0 of 2 | three quarters |
| good tricks wrongly voided | 0 | at most 1 |
| French five best | 4.05 off, constant 6.88 | 1.5 or less |
| FIG three best, 2026 table with its limit of two in a category | reader 2.46, judge's names 2.33, constant 2.13 | reader 2.0 or less |

Four predictions out of six missed.

- **The crashes.** The judge voided two tricks, a swing double gainer 720 (v2) and a gainer triple cork (v4). The reader found both and saw both falls, but wrote "fell after the feet touched", which keeps the trick under our rule. The rule was wrong, not the look. v2 alone is 16.1 points off. Without that run the French error is 2.33.
- **A better sign, found after opening.** The reader marked four falls. In the two that the judge counts (v1) the athlete is up again within a second. In the two that the judge voids, the athlete sits or lies for more than a second. Four cases are not a test. Dropping every fall gives 3.58 on the French total.
- **Three tricks have no row in the French table** and no value from the judge: gainer triple cork, gainer triple full, double gainer. The judge's totals of v7 and v8 are too low without them, so the French error will change once the judge gives the values. Both figures will be kept.
- **Our mistake on FIG.** The limit of two in a category came with the table of March 2026. In May 2025 the 2025 table was in force, without a limit. Our own notes said so since 22 December, and the question above still used the wrong rule. With the 2025 table and no limit: judge's names 1.69, reader 1.71, reader dropping every fall 1.32, constant 2.13. This was computed after opening. The judge's names come out 1.1 points under the panel on average, as expected from a table of basic forms that the panel raises.
- **Names that differ.** Cork against full or B-twist (three times), side flip against back flip or kroc, raiz against cheat gainer, A-twist against kroc touchdown, castaway against Gaet pimp, cork against double cork. Most are about the axis of the body, not the count.
- **Missed.** Two coffee grinders, both among the reader's small moves.

**Answers of the judge on v1 to v8 (24 December, after the results).**

- **What voids a trick.** The part of the body that takes the impact. If the feet carry it and the athlete then goes down on hands or knees, the trick counts (both falls of v1). If the feet only brush the ground and the stomach or back slams, it does not. The triple cork of v4 stays void. The swing double gainer 720 of v2, voided in the marks, may count after all. The judge said "maybe".
- **The same fall under two codes.** The official difficulty of v2 is 6.3. The 2025 table gives 5.7 without the 720 and 10.4 with it, so the FIG panel most likely did not count it. This fits the written rules: FIG drops a trick that ends in a lying fall, the French code takes 5 points and keeps it.
- **Two tricks without a row.** The double gainer is a harder double back flip and the gainer triple full a harder triple full. The judge is not sure of the points, so they are taken at 8.6 and 9.7, as a floor.
- **With these answers** the French error of v1 to v8 is 2.78 (constant 3.52), and 2.16 if the reader had dropped the triple cork. On all twenty blind runs: 2.44 as marked (constant 6.87, closer on 18) and 1.93 with the answers (constant 6.95, closer on 16). The paper gives the first figure in the abstract.
- **The next reader** (`read_runs_v6.js`, sha256 6ff376f210ccc7d6eeca7da5667cbafc1e5260902b4b086d2e8c6c481dd30acb) asks which part of the body took the impact. It has not run yet.

**Correction (24 December, afternoon).** The scorer did not know short names such as "Kroc TD", because the table writes "Kroc TD (regrab)". The reader's trick was dropped and counted for nothing. One of the twenty blind runs changes, v7, by 5.3 points. French error of v1 to v8: 4.71 as marked, not 4.05, and 2.11 with the judge's answers, not 2.78. All twenty: **2.71** as marked, not 2.44 (constant 6.87, closer on 18), and **1.67** with the answers, not 1.93 (constant 6.95, closer on 16). Counts of tricks and names do not move. The fault was found by checking the scorer against the federation's training material.
