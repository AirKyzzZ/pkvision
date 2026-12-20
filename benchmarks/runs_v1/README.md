# Runs v1: whole runs, labelled trick by trick

The second benchmark, for real run conditions: several tricks in one video, any camera, any frame rate. It is empty until the owner labels runs.

- **Labelling:** open `label.html` in a browser, choose a video file, mark where each trick starts and ends, and fill in its name, flips, twists, rotation, travel, what it starts from and the landing. The run itself gets its frame rate, camera, view and the judges' score if there is one. "Download labels" writes `run_labels_<file>.json`.
- **What a strategy must return for a run:** the list of tricks in order, each with a start and end time and the same fields.
- **Scores, to be fixed before the first strategy is run on it:** tricks found and missed, then the Construct v1 scores on the tricks found.
