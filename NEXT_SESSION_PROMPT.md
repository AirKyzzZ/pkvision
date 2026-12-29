# Next session

**Direction since 2026-12-16: an AI judge driven by a frontier model.** In the owner's words, PkVision is research on "a potential AI judge in Parkour": from a video of an athlete in competition, name each trick, turn the names into points, give the athlete a score. A frontier Claude model reads the video, small tools measure, the FIG table scores. Training our own recogniser is paused.

**Where it stands (2026-12-23):** Opus 5.6 reads numbered frames, and nothing is trained. All pages are in `docs/science-superpowers/questions/`.

- Names on 142 fresh clips: 97 exact (68%), test passed (`2026-12-22-names-on-fresh-clips.md`).
- Difficulty of 22 whole runs: order 0.86, raw points worse than a constant, test failed (`2026-12-22-run-difficulty.md`).
- Points: the right name gives the starting points, right counts do not (`2026-12-23-name-to-points.md`, `2026-12-23-counts-to-points.md`).
- Landings: not better than always "clean" (`2026-12-22-landing-sheet.md`). "Did not finish" is not a fall label (`2026-12-23-failed-runs.md`).
- Two judging codes, FFGym 2027 and FIG 2026, scored by `core/scoring/rules.py` (`docs/rulesets.md`).

**Paper:** third draft in `docs/paper/draft-2026-12-23.md`, open points at its end. `paper/` still holds the old text.

**Next step:** the owner's blind labels, any number of the 40 clips, then `scripts/score_blind_runs.py` with the hashes in `2026-12-22-blind-runs.md` and `2026-12-22-opus-votes.md`. Never open the sealed readings before. After that: a second judge, footage with known falls, and a run test with the venue screen covered.

Older pages:

- `docs/science-superpowers/probes/2026-12-14-claude-names-the-trick-results.md`: first naming run, the exact name on 3 clips of 12.
- `docs/science-superpowers/probes/2026-12-15-trick-namer-round-two-results.md`: three reading methods set against each other. None beats the control; flips are right on 9 clips of 10 against the owner's counts, twists on 6 or 7, the site's exact name on 2 or 3 of 12.
- `docs/science-superpowers/probes/2026-12-16-construct-skeleton-counts-results.md`: flips and twists counted by geometry from Parkour Theory's Construct skeletons.
- `.claude/skills/name-trick*/SKILL.md` are the reading methods. `scripts/probe_trick_namer.py` samples clips, searches the catalogue and scores; `scripts/probe_construct_rotation.py` counts rotation on a skeleton.

Where things are: `legacy/` holds the training code, the unused web service and old notes (`legacy/README.md`). `core/`, `scripts/` and `paper/` stay in place for now.

The diagnosis that led to the label repair is in `docs/research/2026-11-26-direction-review.md`. The measured truth of the project lives in `docs/science-superpowers/`. The GVHMR and 3D-mesh pipeline described in older versions of this file is abandoned.

## State before the pivot (2026-11-26)

- 2D skeletons (rtmlib, detector first) on 1,589 clips, a small transformer (CueModel) at gold macro-F1 0.37.
- Direction: repair the labels before touching the model. First step: `docs/science-superpowers/probes/2026-11-26-pt-label-fix-prereg.md`.
- Living branch: `chore/restart-2026-09`. Never push to `main`.

## Rules that do not change

- Pre-register before any run that could change a decision. A null result is reported as a result.
- The 36 clips of `data/labeling/retest_2026-11/queue.json` stay out of every computation. Never open that file in a way that shows names, never print them.
- No clip leaves the machine and no paid call runs without the owner's approval.
- The GPU is shared: launch through `gpu-guard.ps1`, low priority, one job at a time.

## Commands

    python scripts/probe_trick_namer.py search WORDS   # look a move up in the catalogue
    python scripts/probe_construct_rotation.py count --root FOLDER --out counts.json
    python scripts/probe_pt_label_fix.py plan      # label changes, no training
    python scripts/probe_pt_label_fix.py train     # 11 runs, about 15 GPU-minutes
    python scripts/probe_pt_label_fix.py report    # verdict against the frozen rule
    python scripts/probe_flip_yardstick.py explore # rule counter on the dev half
