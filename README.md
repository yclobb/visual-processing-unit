# VPU: eyes and ears for an LLM

**A Visual Processing Unit: a small engine that watches a video and hands a language model a compact pack it can answer
questions from.**

![What a model gets from the demo video](docs/demo-pack.png)

## The problem

Chat models can read pictures but can't watch a video. The usual workaround is to send lots of frames. That is expensive, it
misses anything that happens between frames, and it is completely deaf: no frame shows when the music stops.

## The solution

VPU watches the picture and listens to the sound on an ordinary laptop, then packs an 80-second clip into about **3,000 tokens**:

1. **Pictures:** about 60 small, time-stamped frames spread evenly over the clip, skipping ones that look the same.
2. **Picture notes:** cuts, flashes, and things that appear, with time, place and colour.
3. **Sound notes:** loudness, silences, sudden hits, tempo, key, and where music builds or drops.

```
7.08 cut
11.03 flash 0.78,0.18 white
14.06 appear 0.23,0.36 yellow
17.00 cut black
5.0 120 bpm
17.1 silence 2.0s
```

No training, no GPU, and no rules about any particular game or genre. The notes come from signal processing (optical flow,
onset detection, autocorrelation), so each line can be traced to a formula. One small neural network, YAMNet, decides whether
a sound is music before a musical key is printed.

## Does it help?

**Yes for sound, not yet for pictures.** We tested it blind in two rounds: 23 clips, 138 hard questions. One AI agent wrote the
questions, others answered them seeing only one kind of pack, and another graded the shuffled answers without knowing which pack
they came from. Both packs cost about 3,000 tokens per clip.

| Questions about | VPU pack | Evenly spaced frames |
| --- | --- | --- |
| **Sound (23)** | **16.5** | 11 |
| Everything else (115) | 103 | **107** |
| All (138) | 119.5 | 118 |

- **Sound is where it helps.** Plain frames carry no sound, so their reader has to guess.
- **On pictures it is slightly worse.** VPU uses more but smaller pictures, and its reader put things in the wrong order more often.
- **Overall it is a tie.** VPU won the first round 79 to 76 (of 90) and lost the second 40.5 to 42 (of 48).
- In the first round we also tried one frame a second, at twice the tokens. It scored 73.

The question writers read sound from a loudness table, so the sound questions are about loudness and timing, not about what is
being said. Every question, answer and grade is in [`blind_tests/`](blind_tests/).

## Try it

Python 3.12. The demo draws its own video, so it needs no footage, account or API key.

```
pip install -r requirements.txt
python vpu/get_model.py        # optional: YAMNet, about 14 MB
python demo.py
python demo_video.py           # optional: turns the demo into a short film
```

With your own video:

```
python vpu/clip.py video.mp4 out/clip         # watch and listen (takes as long as the video)
python vpu/pack.py out/clip out/pack          # make the pack
```

Then give the files in `out/pack` to any model that reads images, and ask away.

Live on Windows, for what is on screen now:

```
python vpu/live_see.py screen 60 out/live
python vpu/live_hear.py screen 60 out/sound.txt
```

**Privacy:** live mode only looks and listens while an allowed window is in front (the `ALLOWED` list in `live_see.py`). It never
uses the microphone, never saves sound, and sends nothing anywhere.

## How it works

```
video ──► see.py    what is new once motion is undone  ──► cut / flash / appear ─┐
      ──► hear.py   loudness, onsets, tempo, key       ──► sound notes ──────────┼─► pack.py ─► pack for the model
      ──► frames    two a second                       ──► drop look-alikes ─────┘
```

| File | What it does |
| --- | --- |
| `vpu/see.py` | One rule finds every picture event: a spot is new if its colour is outside everything near it a moment ago |
| `vpu/hear.py` | Tempo, beats, key, sections, hits and silences of a whole recording |
| `vpu/live_see.py`, `vpu/live_hear.py` | The same, decided as it happens |
| `vpu/sound_kind.py` | YAMNet: is this music? |
| `vpu/loopback.py` | What the computer is playing, on Windows |
| `vpu/clip.py`, `vpu/pack.py` | Video in, pack out |
| `vl/` | VL, a small language for describing scenes and motion, with a parser and renderer |
| `attention/` | A tree search that decides where to look next |
| `docs/design.md` | The long-term design. Much of it is a plan, not built yet |

## Who it is for

People who want to ask an AI about a video without paying to send the whole thing, and developers giving an AI assistant live
sight on normal hardware. One use we would like to test next is describing sound events for deaf and hard-of-hearing viewers.

## Known limits

- It describes loudness, rhythm and music, not words: there is no speech recognition.
- Changes smaller than about 5% of the screen are often missed.
- Music notes can be wrong. In the demo it reports a `DROP` at the moment the music stops, and calls A minor E minor.
- The blind tests are small, and the readers, writers and graders were all AI agents.

## Who made it

VPU is a solo project: one student came up with the idea, set the direction, and made the calls that shaped it.

- **Pushed for a hybrid.** When the design was drifting towards a separate system that replaced pictures, they called for
  combining pictures with notes. That is what VPU is today.
- **Wanted one detector, not many.** They asked for scene changes and small flashes to be caught "using the same tech". `see.py`
  now finds every picture event with one rule.
- **Found the real bug.** VPU was printing musical keys over people talking. The AI blamed the measurement. They spotted that the
  measurement was fine and the rule was too broad, then suggested a lightweight AI to tell music apart. On our interview clip,
  false key lines went from 3 to 0.
- **Insisted on blind tests.** They asked for videos of totally different kinds, then for another round on new ones. That round
  showed an early 10-point lead was not real, so the results here are ones we can stand behind.

The code was written by Claude (Anthropic) under their direction. Claude agents also wrote, answered and graded the blind tests.

## Built with

Python, NumPy, OpenCV, PyAV, ONNX Runtime, Pillow and [YAMNet](https://aihub.qualcomm.com/models/yamnet).

Test footage is not included because it belongs to its makers.
