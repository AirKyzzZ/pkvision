# From video to points: does the AI's name reach the right row of each code? (2026-12-23)

**Status: exploratory.** The video readings are already done and scored; only the link to the tables is new. Committed before any link is made.

**Why:** the scorer needs a row of the FFGym or FIG table. The AI names tricks in the words of the Parkour Theory catalogue, and only a few names are spelled the same.

**The link:** three independent agents read text only: the catalogue's definition of each name and the list of rows of one code, without the points. For each name they give the row that is the same movement, or the closest simpler row with what is missing, or "no row". They are not told which names are true answers and which are the AI's. Two of three must agree, else the name counts as "no row".

**Then, on the 142 test clips:** the row of the true name against the row of the name `final` gave.

- Reported for each code: how many true names have a row (coverage); on those, how often the AI's name leads to the same row and to the same points; mean error in points, beside always giving the most common row and the median value of the table rows found on dev.
- A clip whose true name has no row is left out of the accuracy and shown in the coverage.

**Predictions:** the three agents agree on 75% of names. Coverage 55% in the French table, 50% in FIG. Same points on 78% of covered clips in both.

**Limits:** no human has checked the links yet; both sides go through the same links, so a wrong link hides an error when both names share it; bonuses for height, entry or landing are not included.

Credit: Parkour Theory, FFGym, FIG.

## Results (2026-12-23)

| 142 test clips | French table | FIG table |
|---|---|---|
| True names with a row | 91 (64%) | 86 (61%) |
| ...of which the row is the very same movement | 2 | 1 |
| **AI name leads to the same points, of the covered** | **72 (79%, 70 to 86%)** | **69 (80%, 71 to 87%)** |
| `solo` / first `batch` run | 59 / 61 | 58 / 63 |
| Mean error in points, clips where both have a row | 0.35 | 0.15 |
| Always the median value of dev | 0 right, error 2.22 | 6 right, error 1.16 |

- **When the AI's name is wrong, the points are still right about four times in ten:** 12 of 31 in French, 13 of 30 in FIG. The wrong name is often a variant of the same base trick.
- **The tables cover base tricks, not what people do.** Only 1 or 2 of 142 clips are exactly a row. For the rest a judge starts from the closest simpler row and raises it, and neither code says by how much. So these points are a starting value, not a score.
- **About four clips in ten have no row at all,** mostly unusual vaults, wall and bar moves.
- The three agents chose the same row on 286 of 336 names (French) and 295 (FIG), 85 and 88%. No human has checked them.
- Predictions: agreement 75%, coverage 55 and 50%, same points 78%.
- One fix after the first count: four French rows with a bracket in their name were rejected by the script. It moved the French result from 69 of 88 to 72 of 91.
