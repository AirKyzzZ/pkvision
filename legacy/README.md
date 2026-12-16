# Legacy

Code and notes from before the pivot of 2026-12-16, when PkVision became research on an AI judge driven by a frontier model. Nothing here is deleted and the tests that cover it still run.

| Folder or file | What it is |
|---|---|
| `ml/` | Training code (ST-GCN, TCN, MLP, synthetic data) and `trick_physics.py`, the trick definitions the old matcher uses |
| `api/`, `db/`, `worker/` | The web service scaffold that was never deployed |
| `notebooks/` | Colab training notebooks |
| `skeleton_training.zip` | The training bundle that went with the notebooks |
| `CLAUDE_CODE_PROMPT_2026-04-12.md` | Session prompt of April 2026 |

Imports changed with the move: `from ml.x import y` is now `from legacy.ml.x import y`, and the same for `api` and `db`. Run from the repository root.

What did not move, and why: `core/`, `scripts/` and `paper/`. The recognition code, about sixty scripts and forty test files import each other, the science pages under `docs/science-superpowers/` cite them by path, and so do the scripts of the frozen blind test. They move when the judge shows which parts it reuses.

Older pages that mention `ml/...`, `api/...` or `notebooks/...` mean the paths under `legacy/`.
