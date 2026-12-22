# How well does Opus 5.6 name moves it has never been tuned on? (2026-12-22)

**Status: dev part exploratory, test part confirmatory.** Committed before any of these clips is read.

**Why:** the 25 exact names of 49 on Construct come from clips that earlier naming runs had already used. The paper needs a number on fresh clips.

**Clips:** 202 Parkour Theory videos fetched on 2026-12-21 and never read by any method: the 245 fetched, minus the 43 of the name backtest and those in the Construct set. None is in the owner's held-back queue. The order is shuffled with seed 20261222 and the clips get neutral names: the first 60 are **dev**, the other 142 are **test**. The truth is the name of the page the video comes from.

**Catalogue:** all 2,103 moves, rebuilt so that old and new entries look the same, sorted by name, without video links. It was checked that it holds all 202 names. The Construct run searched an older copy that lacked some names; see its correction.

**Strategies on dev:**

1. `batch`: the method of `2026-12-22-name-from-sight.md` unchanged, ten clips per agent.
2. `solo`: the same method, one clip per agent, and the agent may enlarge parts of its own frames.
3. `referee`: three independent `batch` readings, then a fresh agent sees the frames, the names proposed and their definitions, in a shuffled order and without knowing who proposed what, and settles.

**Choice rule:** the strategy with the most exact names on dev goes to test, with `batch` beside it as the frozen baseline. A tie goes to the cheaper one. Wording may be changed on dev only, and each change is listed here before test.

**Test, read once:** exact names of 142 with a 95% interval, and the paired comparison with `batch` (two-sided sign test).

**Predictions:** these moves were added to the site recently, so they should be harder than Construct. `batch` 24 exact of 60, `solo` 27, `referee` 28. On test, `batch` 40% and the chosen strategy 46%. H0 for the test: the chosen strategy is not better than `batch`.

**Second question, same readings: flips and twists.** Three agents who saw no frame turned the catalogue's text into counts, each alone. A clip has a usable truth when all three give the same counts and at least two say the text leaves no doubt: 85 clips (28 dev, 57 test), 39 with a twist, 11 of those with two twists or more. The file has the sha256 `ace9e27a737e44220d0486e577ef59f7edb9cb38001391c25055ae4fbf48d7ea`. A wider set, the 184 clips where all three agree whatever their doubt, is reported beside it with no weight.

- Always reported next to the readers: the constant answers "one flip" and "no twist". On the 55 earlier clips, "no twist" alone is right 35 times.
- Predictions on test: `batch` flips 50 of 57, twists 43 of 57. "No twist" gets 29 of 57 by construction.

Credit: Parkour Theory.
