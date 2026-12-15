# Blind tests

Can a model answer questions about a video better from a VPU pack than from plain frames?

Rounds have 15 clips of about 80 seconds and 90 questions (test23: 8 clips, 48 questions). Every step was done by a separate AI agent that could not see the
others' work ([prompts](prompts/)):

1. A **writer** sees every frame at 2 a second plus a per-second loudness table, and writes 6 hard questions per clip.
2. A **reader** answers from one kind of pack only. Folders have neutral names, so it doesn't know which kind.
3. A **grader** marks the answers 1, 0.5 or 0 in shuffled order, without knowing which pack each came from.

| Pack | What is in it |
| --- | --- |
| FULL | one frame a second (~6,000 tokens) |
| PLAIN | evenly spaced frames (~3,000 tokens) |
| VPU ... VPU5 | pictures + notes, each version of the rule (~3,000 tokens) |
| EVEN | VPU3's notes with evenly spread small pictures |
| VPU5b | the same files as VPU5, read by a second reader: shows how much luck is in a score |

## Scores

| Round | FULL | PLAIN | VPU packs |
| --- | --- | --- | --- |
| test20 | 82 | 74.5 | VPU 73, VPU2 76.5 |
| test21 | 77 | 76 | VPU 75, VPU3 83, EVEN 84.5, VPU4 86 |
| test22 | 73 | 76 | VPU4 76, VPU5 79, VPU5b 78.5 |
| test23 (of 48) | not run | 42 | VPU5 40.5 |

**Read test22 first.** VPU3 and VPU4 were improved while looking at test21's clips, so their test21 scores flatter them: on
test22's new clips VPU4 only tied plain frames. test22 is the fair result for VPU5, the rule in `vpu/pack.py`.

**Then test23,** a smaller second check of VPU5 run with the code in this repo. Its 8 clips come from 4 videos we had used in early
experiments, but not in test20-22. VPU5 won on sound (6.5 to 4 of 8) and lost on everything else (34 to 38 of 40), mostly by
putting things in the wrong order. One reader per pack, so a point or two either way is luck.

`python score.py test22` prints the scores by question type. Each `cNN.json` holds the questions, the key, and every pack's
answer and mark.
