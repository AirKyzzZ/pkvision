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
