# From a full run to the list of its tricks

**Question.** Given a whole competition video, does Opus 5.6 list the tricks that are in it, with the right place, flips and twists?

**Why.** Every trick result so far starts from a clip cut around one trick. In a competition nobody cuts the clips.

**Videos.** The 4 FIG runs the owner labelled: 20 tricks, 280 seconds. Development only: these tricks were used many times. The owner may not have marked every trick, so extra tricks are counted, not called wrong.

**Method, step 1.** Three agents per run, each alone, see the whole video as numbered pictures, 5 a second and 640 pixels wide, and may enlarge any moment from the video. Each lists every trick with start, end, name, flips, twists, direction and confidence. A trick is kept when two of three agents have it.

**Step 2, only if step 1 finds the tricks.** One close-up reading per trick found, as in the naming test, then the points of the active code.

**Measures.** A labelled trick is found when the middle of one window lies inside the other. Then flips and twists within 0.25, both right, out of all 20: a trick not found counts as wrong. Beside it, the same tricks read from hand-cut clips: 20 flips and 17 twists.

**Predictions.** One agent finds 17 of 20, two of three find 18, any of three 19. On the kept list: 17 flips and 13 twists right of 20, 12 with both.
