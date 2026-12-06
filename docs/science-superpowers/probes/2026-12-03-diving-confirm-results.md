# Do the diver-trained skeleton and the gap-aware counter hold on fresh dives? Results (2026-12-06)

Pre-registration: `2026-12-03-diving-confirm-prereg.md`, frozen at commit `94be0ca` (2026-12-03 21:59:56), one minute before the first fresh dive was fetched. Numbers: `2026-12-03-diving-confirm-results.json`. 200 fresh MTL-AQA dives, none of them among the 200 development dives, $0, about 1 h 20 of the RTX 2060. The downloaded segments were deleted after scoring; the skeletons are kept.

## Answer

**Chain validated for somersaults, and the skeleton is the lever.** Both as predicted.

| Chain, 200 fresh dives | Somersault exact | 95% interval | Within half a turn | Answered |
|---|---|---|---|---|
| **H**, diver-trained HRNet + gap-aware counter | **0.875** (175/200) | 0.822 to 0.914 | 0.950 | 200 |
| C, RTMPose + gap-aware counter | 0.655 (131/200) | 0.587 to 0.717 | 0.775 | 200 |
| Constant | 0.225 | | | |

1. **Chain (arm H):** 0.875, above the 0.80 threshold. Predicted 0.84. The development figure was 0.880, so tuning on the development dives did not inflate it.
2. **Skeleton as the lever:** H is 22 points above C (10 required). On the same dives: both right 124, only H 51, only C 7, neither 18. Exact two-sided McNemar p = 2.4e-9 (0.01 required). Predicted confirmed, with C at 0.60.

By true somersault count:

| Somersaults | Dives | H | C |
|---|---|---|---|
| 2.0 | 35 | 34 | 22 |
| 2.5 | 45 | 36 | 36 |
| 3.0 | 35 | 31 | 22 |
| 3.5 | 45 | 38 | 30 |
| 4.5 | 40 | 36 | 21 |

Reported alongside, with no decision weight:

- **Frozen counter on the same skeletons:** H 0.465, C 0.235. The counter matters as well: on the diver skeleton the gap-aware counter adds 41 points.
- **Twist count of the frozen rule:** H 0.695, C 0.505. Answering "no twist" every time gets 0.735 on this sample (147 untwisted dives of 200). Twists are still not counted, as expected.

## How it ran

- **Sample as drawn.** All 200 dives were fetched, none replaced: 35, 45, 35, 45 and 40 dives at 2.0, 2.5, 3.0, 3.5 and 4.5 somersaults.
- **Gate passed.** Two development dives were re-posed before any fresh dive: median torso shift 0.000 pixel and the same flip count, on both arms.
- **Nothing changed after the freeze.** The run used a worktree at the freeze commit. The registration, `scripts/` and `core/` are byte-identical to `94be0ca`, on that worktree and on the branch head. The results file did not exist in any commit before this one. The first segment was written at 22:01:15, after the freeze.
- **The score reproduces.** `score` was run a second time from the stored skeletons and wrote the same file.
- The registrations of this repository are not in the `prereg.sh` format, so the audit above was done by hand with git.

No deviation from the registration.

## Disclosure

- **Three days between the freeze and the run.** The PC restarted on 2026-12-04 before the gate had run. The queue was relaunched on 2026-12-06. Nothing was posed or scored in between.
- **Two pauses.** The GPU guard stopped the pose job after 19 and after 80 dives, for other jobs on the shared card. The job resumes dive by dive.
- **Guard change.** With the owner's approval the guard no longer yields to an Android emulator that belongs to another project. This does not touch the method.

## Exploratory: where it still fails (no decision weight)

- **Arm H is mostly short by half a turn.** Predicted minus true somersaults on its 25 errors: −0.5 on 12 dives, −1.0 on 6, between −1.5 and −2.5 on 4, +0.5 on 3. Arm C mostly loses a whole turn (−1.0 on 25 dives).
- **One source video carries 11 of arm H's 25 errors.** Video 17: 14 of 25 exact. The eight other videos: 161 of 175 (0.92). The cause has not been looked at.
- **Twisting dives are not harder for the somersault count.** Arm H: 125 of 147 untwisted, 32 of 34 at 1.5 twists, 18 of 19 at 2.5.
- **The two skeletons tie at 2.5 somersaults** (36 of 45 each). The gain is at every other count.
- **Nobody is detected on 31% of the annotated frames**, as on the development dives (29%). The counter still bridges long gaps.

## Limits

- **Not a generalisation test of the pose model.** NS-AQA trained it on diving footage, possibly from these same broadcasts. The result says the chain works on broadcast diving. It says nothing yet about parkour.
- **Somersaults only.**
- **Balanced sample**, so 0.875 is not comparable to NS-AQA's published 97.3% or to the pilot.
- **Licence.** The NS-AQA model and weights are for non-commercial use. They are not committed and a product could not ship them.
- One dataset, broadcast footage at 25 fps, one sample of 200.

## What follows

As registered for "validated and lever confirmed": the transfer to parkour, as a new pre-registered test. The diver model on the owner's clips with known tricks first, then on gold clips. Twist counting across gaps comes after.

These 200 dives are now used. About 577 dives of the 720p videos remain untouched for later confirmations.

## Reproduce

```
python scripts/probe_diving_confirm.py fetch
python scripts/probe_diving_confirm.py check
python scripts/probe_diving_confirm.py pose
python scripts/probe_diving_confirm.py score
```

The NS-AQA model code, config and weights go under `data/external/nsaqa` (sha256 of the weights checked at load).
