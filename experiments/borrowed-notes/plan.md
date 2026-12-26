# Borrowed notes, follow-up: plan written before the run (26 December 2026)

This file is not changed after the run. The rules marked "=>" are also in `run.py`, which prints the outcome by itself.

## Why
With Claude's reasoning Qwen3.5-4B got 41% on maths, with the full notes 82%. But it finished only about a quarter of these answers. We stopped the others at 3,000 tokens and asked for a result, and 38 of the 41 extra points came from those. We don't know if Qwen had reached the answer by then or only read it off the note.

## What stays as published
Questions (456 maths, 701 multiple choice, the 161 flagged ones left out), prompts, notes, planted options, seeds, sampling, 3,000 tokens, vLLM 0.35.0, the last question ("The final answer is \boxed{") and the marking. The working has to be written again, because the old texts weren't kept. The same seeds don't give the same words on a GPU, so scores can move by a few points.

**Check first:** the first part repeats four published scores (useless notes 29.2, reasoning 40.6, full notes 82.0, the line 88.6; multiple choice 57.1, 67.5, 92.4, 95.4) and prints both. For each we take the difference per question. If a 99% range leaves out zero, the setup is not the same, and new numbers are only compared with each other. Run 4 is compared with published numbers, so its rates are then given without that comparison. `run.py` prints this check after every part.

## Run 1: is it copying at the stop? (outcome 1a, 1b)
Each of the four versions is written once. Every answer that is still going at 3,000 tokens gets the last question three times, on the same working:
- **as now:** as published;
- **note removed:** the same working, but the prompt is the question without any note;
- **other words:** "I have run out of space, so I stop here and give my result: \boxed{". This has none of the words of the line "The answer is 275".

Numbers: the score of each version for each way of asking, with the share finished; the gaps reasoning − useless, full − reasoning, line − useless, line − full, for each way.

**1a.** Of the part of full − reasoning that comes from stopped answers, how much is gone when the note is removed? Both versions lose their note, so losing the reasoning itself cancels out. It can pass 100%.
=> A, copying: the whole range is above 50%. B, it was in the working: the whole range is below 50%. C: anything else. If the stopped answers bring no clear jump this time (range not above 5 points), there is nothing to explain, and the post's sentence about them has to go.
- **A.** The post may say: "When we took the note away before the last question, the same answers fell from 82% to X%, and those with only the reasoning from 41% to Y%. So Qwen mostly read the answer off the note." Both numbers are needed: only the gap between them counts. The word "copy" is then earned for the right answers too.
- **B.** "Taking the note away before the last question changed little (X%). By then the answer was in Qwen's own working." Then the post must not call the jump copying at the stop. The script also counts how often the working quotes the note's answer. If the answers that stay right are mostly quoted ones, add "often because it had already copied it from the note". The share in the reasoning version, which has no answer to quote, shows how often that count is wrong.
- **C.** Give the share and its range, and say that both happen.

**1b.** The line beat the full notes by 6.6 points on maths and 3.0 on multiple choice. Our stop words are almost the line's own words.
=> A, our words did it: with other words the lead is no longer clear of zero, and the loss is. B, not our words: the lead is still clear of zero. C: anything else. If there is no clear lead this time, there is nothing to explain.
- **A.** "One line scored higher than the full notes, 89% to 82%, but only with our wording of the last question."
- **B.** "One line did better than the full notes, whichever way we asked." The sentence "that may have helped it" goes.
- **C.** Say "about as well as the full notes" and drop "better".

**Control:** useless notes with the note removed should score about the same as before. If they fall clearly (range above zero, the script prints CAUTION), removing a note does harm by itself, and the post must say so next to 1a.

**Never right before:** the same scores on the 221 maths and 123 multiple-choice questions that Qwen got wrong in all four published tries without the answer. If they fall to near zero without the note, that is the plainest example of copying. If they stay high, seeing the answer early helped it to a result it can then give by itself. This is an example for the text and decides nothing.

## Run 2: the missing version (outcome 2)
The reasoning, then "So the answer is [right]." It is built like the published version with the wrong answer. Same questions, same last question as now. Its last line is close to our stop words, just like the single line, so it is also asked with the other words.
Numbers: its score minus the full notes and minus the line; the same for answers it finished by itself and got right.
=> Checked in this order. B, lower: the range of (this − full notes) is below zero. C, higher: it is above zero. A, the same: the range includes zero and lies within ±7 points. D, not clear: anything else. Then nothing is said about it, except the range. If the other words give another letter, the result depends on how we ask, and the post makes no claim from run 2.
- **A.** The amber part of the bars is the answer. "Added once the answer shows" may become "added by the answer", with the largest gap the range allows.
- **B.** The last steps of Claude's working count too. Keep "added once the answer shows" and say how many points they are worth.
- **C.** Claude's last steps are not needed, and a plain answer is easier to use.
- **This − the line, finished and right:** above zero means that the reasoning still helps a model that already has the answer. That is the best evidence that it is used. Around zero means that we see no such help.

## Extra, a few minutes: the answer shown only at the stop
Working that never saw the answer (reasoning, useless notes) gets the full note or the line only for the last question.
Number: which part of the jump (full − reasoning) this gives by itself.
=> A: the whole range is above 50%. B: the whole range is below 50%. C: anything else.
- **A.** Qwen can score this high without any help on the way. The post may say: "We showed the full notes only after the 3,000 tokens, and the score still went from 41% to X%."
- **B.** The answer has to be there from the start to have its full effect, and "copying at the stop" is too simple, also if 1a says A.
- **C.** Give the number with its range, or leave it out.
- The useless notes with the line are printed as a second example and decide nothing.

## Run 4: wrong answers with room (outcome 4), if time allows
Thinking on, 16,000 tokens, the 94 multiple-choice questions of the published thinking check. Versions in this order: the wrong line, the reasoning + the wrong answer, the right line. With little time only the first one or two run.
Numbers: how often it picks the planted option, against the published run with thinking off on the same 94 questions (53% and 29%; on all 701 it was 57% and 35%), and against no note with thinking on (5%); how many of these answers were stopped. The range will be about ±10.
=> A, much less copying: clearly below thinking off, and less than half of it. B, still copying: the whole range is more than 15 points above "no note". C: not clear. If both A and B hold, A is printed and both are true. The letter is for the wrong line. The reasoning + the wrong answer is reported with its numbers only.
- **A.** Add to the bullet on wrong answers: "With thinking on and 16,000 tokens it was X%, so this is much weaker when the model can think first."
- **B.** "Even with thinking on and 16,000 tokens, it took the wrong option X% of the time." The limit is then not the main reason.
- **C.** Give both numbers and the range, and say that 94 questions are too few to tell.
- **The right line** shows whether thinking on lowers trust in right answers too. If it stays near the published 97%, say so in half a sentence.
- Thinking and room change together, so neither can be named alone. In A, write "with thinking on and more room" and not "room" alone.

## Ranges
95%, from drawing the questions again 5,000 times. Differences are always per question. Each version is written once per question, so luck in the writing is part of the range. Maths and multiple choice are never pooled. If they disagree, the post says so.

## Order
Maths (runs 1 and 2), multiple choice (runs 1 and 2), the extra, run 4. The order of the questions is random, so any finished part is a fair sample. The other small model isn't tested, so none of this may be said about it.
