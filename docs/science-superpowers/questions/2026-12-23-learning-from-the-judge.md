# Can the judge's quick answers make the run reader better?

**Question.** The reader lists the tricks of a full run and the owner, a current national judge, marks each one right or wrong, with the right name when it is wrong. Do these answers, given back to the reader as words and examples, raise the share of right names on runs it has not read?

**What this is not.** No weights of the language model change, so this is not reinforcement learning. The answers change the page of words, the examples and the way confidence is read. The marked runs also become data for a small model of our own later.

**Batch 1, eight runs (j1 to j8).** Drawn with a fixed seed from the 24 competition runs not used for trick lists before. Other agents read the same videos on 22 December for run difficulty; none of that is shown to these readers. Second method, unchanged, with the page of words of 23 December evening (sha256 e3b637428f72): scoot, trapdoor, coca cola and speed step added, and the example "touchdown raiz cork" removed, since it may have suggested a wrong name.

**Use.** Batch 1 is scored first, as a test of the method as it stands, with the list visible to the judge. Only then is it used to improve the page of words. The next batch comes from the 16 runs left and is scored before it is used. The 57 clips, the 142 naming clips, the 40 blind clips and the reserved clips stay out.

**Predictions for batch 1.** Real tricks 97%, flips 97%, twists 94%, names 78% (75% on the four earlier test runs). Names right at high confidence: 88%.
