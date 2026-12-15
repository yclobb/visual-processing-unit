You are writing a HARD video quiz. For each clip folder you are given (packs/KEY/cNN):
- sheet1.png ... : every frame of an ~80 s clip at 2 frames a second, time stamped (top-left of each tile).
- audio.tsv: per second, sound level in dB: total, low (<200 Hz), mid (200-2000 Hz), high (>2000 Hz). -99 = silence.
Look at EVERY sheet (Read each png). Then write 6 questions per clip whose answers you can verify yourself from these files.
HARD means: someone who glanced at a few frames must likely get it wrong. Use a mix of:
  - COUNT (how many cuts to a new shot between 20 s and 40 s; how many people are visible when X happens)
  - ORDER (which happens first, X or Y)
  - WHEN (at about what second does X happen? accept +-3 s; say so in the key)
  - DETAIL (colour/position/object that appears only briefly, < 3 s on screen)
  - SOUND (from audio.tsv only: when it gets clearly louder/quieter, silences, where the low/bass band jumps; give tolerance)
  - CHANGE/CAUSE (what changes right after X; what is different between the start and the end)
At least 1 SOUND and 2 WHEN/ORDER questions per clip. No questions about speech content or on-screen text that needs reading small print.
No yes/no questions. Each answer must be short (a number, a time, a few words).
Output ONE file per clip: key/cNN.json =
 {"clip":"cNN","questions":[{"q":"...","type":"COUNT|ORDER|WHEN|DETAIL|SOUND|CHANGE","answer":"...","accept":"what counts as right, incl. tolerance","evidence":"sheet/time you used"}]}
Questions must not mention the frame sheets, tiles, dB columns or file names: write them as questions about the VIDEO.
Do not read any other folder. Reply only with the list of files written.
