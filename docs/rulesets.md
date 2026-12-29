# Judging modes

One description of a run goes in, and each mode turns it into its own score sheet. A mode is one file in `data/rulesets/`; the scorer (`core/scoring/rules.py`) is shared. To add a federation or a season, copy a file, change the numbers and the trick table, and run `python -m pytest tests/unit/test_rules.py`.

| | `ffgym_2027` | `fig_2026` |
|---|---|---|
| Difficulty | 5 best tricks, no cap | 3 best tricks, at most 2 from one category |
| Composition | 9: movement, connections, diversity | none |
| Execution | 45: safety 30, landings 2.5, flow 10, flow quality 2.5 | 15: safety 6, landings 3, flow 5, flow quality 1 |
| Repeated trick | only the best variation counts, as our judge applies it | never counts |
| Two linked tricks | one raised trick, or two, whichever is better for the athlete | two tricks, the second one raised by the judge |
| Heavy fall | costs 5 points, the trick still counts | costs points, the trick does not count |
| Crash without the feet first | the trick does not count | the trick does not count |
| After 45 s | nothing is judged | only execution is judged |
| Slow to start | -2 after 30 s, out after 120 s | out after 30 s |

`fig_2025` is `fig_2026` with the table of 2025: 32 other values, no gainer double cork, and no limit for each category. Use it for events from January 2025 to 29 March 2026. The table is dated April 2025, so the first events of 2025 are assumed to follow it.

The French mode is for the Fédérale and Performance levels. Elite uses an adapted FIG grid that we do not have.

## What the scorer needs to be told

- **Run:** `seconds`, from the first clear movement to the crossed arms. Nothing counts after that, or after the maximum time.
- **Tricks:** name, start time on the same clock, and `adjust`, the points a judge adds or takes off for take-off, landing surface, distance, body shape and links. Both codes list what raises a trick, and neither gives amounts for the raises. FIG gives one amount for a cut: 0.3 to 0.5 for a flip that should stay on its axis and tilts without intent. The French code says to find the raised value by comparing with other tricks of the grid.
- **Same trick under another name:** `same_as` gives the row that a trick repeats, for a variant that has no row. A link repeats its harder trick.
- **Links:** the two tricks, the value of the pair, and `split_bonus`, the raise when they count apart. A link is not paid as one trick when one half is lost.
- **Events:** what went wrong and when, in neutral words (`imbalance`, `one_knee`, `stop`...), with a size from 1.
- **Overall ratings:** landings, flow and, in France, the three composition boxes.

Tricks missing from the table and events a code has no rule for are listed on the sheet, never dropped in silence.

## Readings to confirm

- Hands down and both knees have no line in the French code. Hands that save a landing are read as an imbalance of 0.1 to 0.5, from the amounts one trained judge gave on ten landings. Both knees are read as a fall after the feet (3). The file marks such readings with `reading`.
- A roll, a macaco or hands used to turn are part of the movement when the athlete chose them. The event is sent with `chosen: true` and costs nothing.
- The French code does not print when a fallen trick loses its difficulty. A national judge we asked does not count a trick that costs more than 5 safety points. So a heavy fall after the feet (5) keeps the trick, and a landing without the feet first (30) loses it. The limit is `voided_above_safety` in the file. What decides is the part of the body that takes the impact. If the feet carry it and the athlete then goes down on hands or knees, the trick counts. If the feet only brush the ground and the body slams, send `no_feet_first`.
- The French grid has no gainer triple full and no double gainer. The judge sees them as harder variations of the triple full (9.7) and the double back flip (8.6), and is not sure of the points. Until then they are scored at those values, as a floor.
- A trick above the level's limit counts nothing and gives a warning. The French code forbids it without naming a cost. The limit looks at the value of the table, not at the raise, and at each trick of a link apart.
- Final score is taken as difficulty plus composition plus execution minus time penalties.
- The French grid has yellow cells that its colour key does not explain. They carry no direction.

- **Grid of the season:** the 2026 grid took one point off for a flip off its axis. The 2027 grid no longer has that line, and the 2026-2027 regulations leave the amount to the judge, so the French mode has no fixed cut.
- **Variations of one trick:** page 25 of the regulations counts a tucked back and a layout back as two tricks, once per run. The national judge we work with counts only the best one, with a small raise for the layout, and we follow the judge. To score by the printed text, set `repeat` to `one_variation` in `ffgym_2027.json`.

Sources: FFGym, Règlement technique Parkour 2026-2027 and Grille de difficulté 2027; FIG, Code of Points 2025-2028 and Tables of Tricks 2025 and 2026.
