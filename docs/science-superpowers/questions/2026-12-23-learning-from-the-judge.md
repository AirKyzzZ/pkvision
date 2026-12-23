# Can the judge's quick answers make the run reader better?

**Question.** The reader lists the tricks of a full run and the owner, a current national judge, marks each one right or wrong, with the right name when it is wrong. Do these answers, given back to the reader as words and examples, raise the share of right names on runs it has not read?

**What this is not.** No weights of the language model change, so this is not reinforcement learning. The answers change the page of words, the examples and the way confidence is read. The marked runs also become data for a small model of our own later.

**Batch 1, eight runs (j1 to j8).** Drawn with a fixed seed from the 24 competition runs not used for trick lists before. Other agents read the same videos on 22 December for run difficulty; none of that is shown to these readers. Second method, unchanged, with the page of words of 23 December evening (sha256 e3b637428f72): scoot, trapdoor, coca cola and speed step added, and the example "touchdown raiz cork" removed, since it may have suggested a wrong name.

**Use.** Batch 1 is scored first, as a test of the method as it stands, with the list visible to the judge. Only then is it used to improve the page of words. The next batch comes from the 16 runs left and is scored before it is used. The 57 clips, the 142 naming clips, the 40 blind clips and the reserved clips stay out.

**Predictions for batch 1.** Real tricks 97%, flips 97%, twists 94%, names 78% (75% on the four earlier test runs). Names right at high confidence: 88%.

**Batch 1 was read (23 December, before the judge opened it).** 57 tricks in 8 runs, 43 agreed by the readers and 14 settled by a fourth. sha256 of the merged list: 79badbfc9ed6c492be6db612616b360f8f41160cf8d4374e62a8746c7c9de2cd.

**A leak, found before scoring.** The tool that starts the readers also passed them the owner's last message, which said that there is no touchdown raiz in "the test run" (the owner's own run, not one of these eight), and gave the path of the file with the owner's 57 counts. No reader reported opening that file, and several wrote that they did not. The file is about other clips. The message can have moved one kind of name: all three readers of run j1 mention it for its last trick, which the list calls a raiz. That trick is scored with the others and the score is also printed without it.

**How the judge marks.** One trick at a time, looped, with name, flips and twists shown. "Right" means all three are right. For "wrong" the judge gives the name and both counts, so a wrong name no longer hides a wrong count. "Not a trick" and "cannot tell" are also possible. The confidence of the reader is not shown. Tricks marked "cannot tell" leave the score and their number is printed. A missed trick is counted only on runs that the judge says were watched whole.
