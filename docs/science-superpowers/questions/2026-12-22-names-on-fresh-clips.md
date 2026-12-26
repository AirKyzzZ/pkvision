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

## Dev results and changes before the test (2026-12-22)

| 60 dev clips | Exact | In its three | Fresh tokens a clip |
|---|---|---|---|
| `batch`, three runs | 23, 27, 25 | 29, 34, 33 | 26,000 |
| most frequent name of the three | 26 | 31 | 78,000 |
| `solo` | **29** | 36 | 88,000 |
| `referee` | **29** | 39 | 111,000 |

- Some reader proposed the right name on 45 of the 60 clips. Choosing is the weak step.
- `solo` and `referee` are each right alone on 7 clips. By the rule, the tie goes to `solo`.
- Counts on the 28 dev clips with a usable truth: `solo` flips 26, twists 25; the constant answers 19 and 17. On the 11 clips with a twist: 8.
- The agents share one scratch folder and overwrote each other's enlarged pictures a few times. They noticed and redid them. From now on each one uses its own file names.

**Added strategy, tried on dev only:** `final`, one agent per clip that reads the frames first, then gets every name proposed by the three `batch` runs and by `solo`, in random order, and settles with a list of detail questions written from the dev errors (take-off, shape, twists, second part, landing). It goes to the test in place of `solo` only if it has more exact names on dev. Prediction: 34 of 60. The dev clips taught it the list, so its dev score is flattering.

**Pictures:** on 8 test clips the athlete was found in less than 20% of the frames, and the readers get the whole picture instead of the crop. No dev clip is in that case. The rule uses the detector's count only, not the answers.

## Frozen for the test (2026-12-22, before any test clip is read)

`final` finds **33 of 60** exact names on dev (42 in its three) against 29 for `solo`, so it goes to the test. It is right on 33 of the 45 clips where the right name was proposed, and on none of the other 15.

- **Baseline on test:** the first `batch` run. **Chosen:** `final`, fed by three `batch` runs and `solo`, exactly as on dev. All of them are read once and all are reported.
- **Primary:** exact names of 142 for `final`, and `final` against the first `batch` run, two-sided sign test.
- **Counts:** flips and twists of the median of the three `batch` runs, of `solo` and of `final` on the 57 test clips with a usable truth, beside the constant answers.
- **Predictions:** `batch` 38%, `solo` 45%, `final` 50%; `final` twists 45 of 57.

## Test results (2026-12-22, 142 clips, read once)

| 142 test clips | Exact | 95% | In its three |
|---|---|---|---|
| **`final` (chosen)** | **97 (68%)** | 60 to 75% | 107 |
| `solo` | 86 (61%) | 52 to 68% | 92 |
| most frequent name of three | 80 (56%) | 48 to 64% | 86 |
| `batch`, first run (baseline) | 79 (56%) | 47 to 64% | 88 |
| `batch`, second and third runs | 76, 79 | | 83, 88 |

**Primary: H0 is rejected.** `final` is right alone on 21 clips, the first `batch` run on 3 (p < 0.001). Against `solo`, 15 to 4 (p = 0.019, not planned).

| 57 clips with a usable truth | Flips | Twists | Twists, on the 28 with a twist | On the 6 with two or more |
|---|---|---|---|---|
| **`final`** | 55 | 51 | 24 | 5 |
| `solo` | 54 | 49 | 22 | 4 |
| median of three `batch` | 53 | 47 | 22 | 4 |
| one flip, no twist | 27 | 29 | 0 | 0 |

**Reading.**

- **Where it is weak:** moves with a twist, 39 of 67, against 58 of 75 for the others. By family: no flip 30 of 33, vaults 19 of 23, bars 27 of 40, walls 38 of 60.
- **Its confidence means something:** right on 72 of 86 clips when it says high, 25 of 53 on medium, 0 of 3 on low.
- **Choosing is no longer the weak step.** Some reader proposed the right name on 114 clips, and `final` kept it on 96. On the other 28 it found it once.
- **Many errors are one detail away** (Palm Spin Gainer for Palm Spin Gainer Pike, Flyaway Zero for Flyaway Cork Zero). They count as wrong.
- **Cost:** about 255,000 tokens a clip for the whole chain, as reported by the runs.

**Predictions against results:** `batch` 38%, got 56%. `solo` 45%, got 61%. `final` 50%, got 68%. `final` twists 45 of 57, got 51.

**Why is the test better than dev?** `batch` got 23 of 60 on dev and 79 of 142 on test, with nothing changed (p = 0.025). The split was drawn at random, so chance is the likely reason, and the two together (102 of 202, 50%) may be the fairer figure for `batch`. Because the jump was suspicious, every command of the 329 agents was searched afterwards: none opened a sealed file, the project's folders or the web, and none read another agent's saved output.

**Limits.** The clips are catalogue demonstrations, one move each, cut and often filmed close: a competition run is harder. The catalogue is given and holds the right name. The videos and names are public, so the model may have met them in training. Some catalogue entries share one definition under two names.

## Three checks added on 2026-12-23

**The wider count set, promised above and forgotten until now.** On the 184 clips where the three agents agree, whatever their doubt, dev and test together:

| | Flips | Twists |
|---|---|---|
| `final` | 155 (84%) | 146 (79%) |
| `solo` | 151 | 146 |
| `batch`, first run | 151 | 135 |
| always "one flip, no twist" | 103 | 103 |

On its 134 test clips `final` gets 116 and 107, the constant 73 and 74. That is well below the 55 and 51 of 57 on the clear clips. The truth is less sure here, so these errors mix the reader's and the truth's. The clear set still flatters the reader, and both must be shown together.

**Twin definitions.** 3 of the 142 test names share their description with another entry. None of the wrong answers of `final` is such a twin, or an alias of the right name.

**Names printed in the prompts.** One test answer, a basic move, is printed in the list of detail questions that only `final` reads. The two names printed in the main prompt are not test answers.
