# Does the 3D body help a vision-language model name the trick?

**Why.** The judge asked for it on 24 December, after marking 36 runs: give the model the rebuilt body and its joints next to the pictures. We tried it once, on 23 December, for counts only: 57 clips, twists right on 47 with pictures and 48 with pictures and body. The body of another clip did as well as the right one.

Two things have changed. The errors that are left are not counts. They are about the axis of the body (cork, full, B-twist), the direction (side flip, back flip, kroc) and what happens after a fall. A body in 3D holds this, and our earlier test never asked for it. And we now have the judge's own names on whole runs.

**Material.** The eight runs of the 2025 final, v1 to v8, 47 matched tricks. The judge's names and the reader's errors are known to us, so this is a development round. It can show that the idea is worth a blind test. It cannot prove it.

**The body.** NLF on a 384 pixel crop around the athlete, 30 frames a second, on the owner's PC. Nothing is trained.

**Step 1, before any reader.** Is the body good enough? For each trick: the share of frames where the crop holds the right athlete, and whether the drawn body follows the pictures through the upside-down part. We look at all of them. If fewer than half of the 47 are usable, we stop, because the reader would only learn to ignore the drawing.

**Step 2, three arms, same reader, same pictures, same tables, one trick at a time in a run.**

1. Pictures alone.
2. Pictures and body: the body drawn from the side and from behind for each frame, and a short table: tilt of the flip axis, direction of travel against the chest at take-off, height of the hips at take-off, top and landing, distance, and how long the hips stay low after the landing.
3. Pictures and the body of another trick, as a control for looking twice.

**Measures.** Same row as the judge, on the usable tricks. Then the four falls: does the time spent low separate the two that the judge voided from the two that count?

**Predictions.** Fewer than 35 of 47 bodies are usable, since the camera cuts and the athlete is small in the wide shots. Names: 34 alone, 36 with the body, 34 with the wrong body, so no clear gain on names. The time spent low separates the four falls.

**What we do with it.** If arm 2 beats both others by at least four tricks, it goes to a blind test on new runs. Otherwise the body stays out of the reader, and it is kept for what the pictures do not give: heights, distances and the time on the floor.

**Changed before any body was seen (24 December).** The judge explained what makes a fall void a trick: not the time on the floor, but the part of the body that takes the impact. If the feet carry it, the trick counts, even with hands and knees after. If the feet only brush the ground and the body slams, it does not. So the four falls are checked with the speed and height of the hips at the first contact of the feet, and the time spent low is only given beside it. After this answer one trick out of the four is void (the triple cork of v4), so this can only be an illustration.
