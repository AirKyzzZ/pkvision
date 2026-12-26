# From a full run to the list of its tricks

**Question.** Given a whole competition video, does Opus 5.6 list the tricks that are in it, with the right place, flips and twists?

**Why.** Every trick result so far starts from a clip cut around one trick. In a competition nobody cuts the clips.

**Videos.** The 4 FIG runs the owner labelled: 20 tricks, 280 seconds. Development only: these tricks were used many times. The owner may not have marked every trick, so extra tricks are counted, not called wrong.

**Method, step 1.** Three agents per run, each alone, see the whole video as numbered pictures, 5 a second and 640 pixels wide, and may enlarge any moment from the video. Each lists every trick with start, end, name, flips, twists, direction and confidence. A trick is kept when two of three agents have it.

**Step 2, only if step 1 finds the tricks.** One close-up reading per trick found, as in the naming test, then the points of the active code.

**Measures.** A labelled trick is found when the middle of one window lies inside the other. Then flips and twists within 0.25, both right, out of all 20: a trick not found counts as wrong. Beside it, the same tricks read from hand-cut clips: 20 flips and 17 twists.

**Predictions.** One agent finds 17 of 20, two of three find 18, any of three 19. On the kept list: 17 flips and 13 twists right of 20, 12 with both.

## Results of step 1 (2026-12-23)

| | Found, of 20 | Flips | Twists | Both | Tricks listed |
|---|---|---|---|---|---|
| Three readers, each alone | 20, 20, 20 | 20, 20, 20 | 19, 18, 18 | 19, 18, 18 | 24, 24, 28 |
| **Two of three agree** | **20** (84 to 100%) | **20** | **18** (70 to 97%) | **18** | 24 |

- **Nothing is lost by giving the whole video.** From hand-cut clips one reading got 20 flips and 17 twists. Predicted: 18 found, 17 flips, 13 twists.
- **The two errors:** a triple full read as a double, with medium confidence, and a side flip over a rail read with one twist, with low confidence.
- **Three kept tricks carry no label:** two flips and a wall spin, seen by all three readers.
- **Names often use other words than the judge's.** "A twist" is read as "webster half" three times, "cartwheel flip" as "back handspring step-out". Which is right is for the judge.
- **Limits.** 20 tricks from four runs, used many times before, and the counting rule in the prompt follows the owner's cork convention. This is development, not proof.
- **Audit:** 915 tool calls by 12 agents, none outside their folder.

## Fresh runs, fixed before they are read

The same method, unchanged, on 4 of the 32 finished 2022 runs, drawn by seed 20261223 and never labelled trick by trick. The videos stop 24.5 seconds before the end, before the score. There is no truth yet: the owner will check the lists on a page, and may mark one run before seeing its list. The close-up reading of step 2 is dropped for now, since each reader already takes a close look.

Predictions, for the day the owner checks: at least 90% of the real tricks on the kept list, flips right on 95%, twists on 80%. All three readers keep the same trick on 80% of the list.

## The known runs linked to the two tables (2026-12-23)

Three agents linked the 24 kept tricks to rows, points hidden. **Every trick has a row in both tables, and it is the very same movement for 17 (French) and 16 (FIG).** On catalogue clips that was 2 of 91 and 1 of 86: competition tricks are much closer to the tables than catalogue moves are. No human has checked these links, and the 24 tricks come from four runs.

The lists play over the video on a local page, with the starting points of either code and buttons to correct each trick. Starting points are not a score: no raise, no landing, no execution.

## The fresh runs are read and sealed (2026-12-23)

12 readings, none lost, 968 tool calls, none outside the readers' folder. **30 tricks kept in four runs (9, 9, 9 and 3).** All three readers saw 26 of them (87%, predicted 80%), and all who saw a trick gave the same flips and twists on 27. No trick was seen by one reader only. Agreement is not accuracy: nothing is known yet on how many are right.

The kept list has the sha256 `03626043fe2ff3d79f9a421fa184a82ecf0cb3d80dfa3de348b38f451673b019`, written before the owner checks any run. On the page the list is hidden for these runs until the owner asks for it, and each mark records whether the list was visible.

**Links of the fresh runs.** Of the 30 tricks, 22 are exactly a French row and 23 a FIG row; 6 and 6 have a closest simpler row, 2 and 1 have none the agents agree on. The best tricks of one run in the French list include a move read with low confidence, so the totals on the page are only as good as the list.

## The owner checked all eight runs (2026-12-23)

| | Fresh runs (30 tricks) | Known runs (24) |
|---|---|---|
| Real tricks, none invented | 30 | 24 |
| Flips right | 30 | 24 |
| **Twists right** | **28 (93%, 79 to 98%)** | 22 |
| **Name accepted as written** | **21 (70%, 52 to 83%)** | 16 |

- **Missed:** one wall spin on the fresh runs. The owner also marked two cartwheels, a coffee grinder, a wall roll and a helicoptero, which the readers were told to leave out. A judge wants them listed too.
- **The list was visible.** The owner opened it before marking anything on every run, so missed tricks may be undercounted and agreement flattered. Flips and twists were shown beside each name. A name marked wrong with no word on the counts is taken as right on the counts.
- **Most wrong names are vocabulary, not vision.** "Webster half" is "A-twist" for the owner, and A-twist is a row of both tables. A flip from one foot is "swing" for the owner; in the tables "Swing" rows are bar moves. This changes the points and needs the owner's answer.
- **The readers know when they may be wrong on twists.** With high confidence, 29 of 29 twist counts are right. The three readers differ on 5 of the 54 tricks, and 3 of the 4 twist errors are among those 5.
- **Predictions:** 90% found, 95% flips, 80% twists. All were passed, with the limits above.

## Second method, fixed before it runs

Changes, all taken from these corrections: the names of both tables are given to the readers, without points; a short word list from the owner's corrections; floor moves in a list apart; the readers name the row themselves; and when the readers differ on the counts, or fewer than three saw the trick, a fourth agent looks again at every frame of the flight and settles it.

It is tuned on the 4 fresh runs and known run 3, which are now development. If it gets more names and no fewer counts than the first method there, it is frozen and read on 4 other runs, never seen. Predictions on the five runs: 90% of names by table row, all counts but one right.

**The word "swing" (same day).** Asked which row a one-foot backward flip belongs to, the owner said that if "swing" is only for the bar, "swing" was not the right name. In both tables it is only for the bar. So "gainer" and "double gainer" stand on two of the nine rejected names of the fresh runs, which makes 23 of 30 (77%). The first figure, 21 of 30, stays the main one: this change came after my question.

## Second method on the five development runs (2026-12-23)

39 listed moves of the first method, checked by the owner. Four "gainer" names were open when this was scored and are left out of the names.

| | First method | Second method |
|---|---|---|
| Right row of the French table, of 33 | 22 | **27** |
| Twists right, of 39 | 34 | 35, with two moves in the other list |
| Moves the owner accepted and it does not list as tricks | 0 | 2, a hip circle and a shrimp, listed as small moves |
| Wall spin missed before | no | found |

- The small moves the owner marked are found: both cartwheels, the coffee grinder and the wall roll. The helicoptero is listed as a cartwheel.
- It fixed two twist errors and made a new one, on a back handspring read as a cork. One old error stays.
- **My predictions were too high:** 90% of names, and all counts but one.
- It lists two spins on walls that the owner has not judged.

**Decision.** More names, one more twist right. The two bar moves are a matter of definition, so one change is made: a body that turns over around a bar is a trick. The meaning of "swing" is added to the word list. The method is now frozen, without another reading of these runs.

## Test of the second method, fixed before it is read

4 other finished runs of the 28 left, drawn by seed 20261224. On the page the list stays closed until the owner says that all tricks are marked. Primary: share of names right, by the owner. Predictions: 80% of names, 95% of flips, 90% of twists, and 90% of the tricks the owner marks before seeing the list.

**The test runs are read and sealed (2026-12-23).** 17 agents, none lost, 1,153 tool calls, none outside their folder. The list has the sha256 `c963094445b27413bc1df0e5fabdfadac57c86525aba52e150dc17bc444c8ccd`, written before the owner sees these runs on the page. The word list given to the readers has the sha256 `9c5a4946c474b2094d3b7f34982983e6444f39e702ed487c5efc3f6e0ea9e19d`.

## Test of the second method, read once (2026-12-23)

The owner judged all 24 tricks of the four runs.

| | Result | 95% interval | Predicted |
|---|---|---|---|
| **Names right (primary)** | **18 of 24 (75%)** | 55 to 88% | 80% |
| Flips right | 24 of 24 | 86 to 100% | 95% |
| Twists right | 23 of 24 (96%) | 80 to 99% | 90% |
| Listed moves that are real tricks | 24 of 24 | 86 to 100% | none |
| Tricks marked before the list that the AI also has | not measured | | 90% |

- **Missed tricks are not measured.** On each run the owner put one empty mark to open the list, then removed it. No missed trick was reported, but with the list in view. The page must not be the only guard next time.
- **The gain over the first method is not shown:** 75% here, 70% on the first four runs, on different runs and few tricks.
- **The six wrong names.** Two miss the "scoot" entry of a triple and a double full, with the counts and the row right. One calls a scoot into a back full a side full. One lists a flyaway and a back flip apart where the judge sees one combination, a flyaway trapdoor. One is a double flyaway opened between the flips, a "coca cola" for the owner, a word in neither table. One is a side flip read as an A-twist, the only wrong count.
- **Combinations carry points.** The French table has "Swing gainer trap door" at 10.6. The two moves apart are 3.1 and 3.0.
- **Confidence:** 12 of 14 names right at high, 5 of 8 at medium, 1 of 2 at low. The wrong count was at medium. Over the 12 runs, no twist count given with high confidence was wrong: 43 of 43, first method on eight runs and second on four.
- **A display fault of mine:** the page cut the name "cartwheel (round-off) triple full" to "cartwheel". The owner's correction names another entry, so it stays wrong.
- As before, a wrong name with no word on the counts is taken as right on the counts, and the owner saw the counts.

**When the fourth reader is called (as run).** When the counts differ, when fewer than three readers saw the trick, or when the three readers give three different French rows.

## Correction, 2026-12-23

This page calls the test runs "never seen". They were new to the readers that listed the tricks. Other AI judges had read the same videos on 22 December to score run difficulty. The two groups share no memory and no notes, and the listing method was not tuned on these runs before they were read.
