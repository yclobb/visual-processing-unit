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

Tested blind on 15 new clips with 90 hard questions. One AI agent wrote the questions, others answered them seeing only one kind
of pack, and another graded the shuffled answers without knowing which pack they came from.

| What the model was given | Tokens per clip | All 90 | Sound (15) | Other (75) |
| --- | --- | --- | --- | --- |
| **VPU pack** | ~3,000 | **79** | **10** | 69 |
| Evenly spaced frames | ~3,000 | 76 | 7 | 69 |
| One frame a second | ~6,000 | 73 | 5 | 68 |

**What this does and doesn't show.** VPU gave the best score at half the tokens of the full video, and a second reader of the
same VPU packs scored 78.5. But the lead is 3 questions out of 90, which is small. All of it comes from sound; on everything
else the packs tie. The question writers read sound from a loudness table, so these are questions about loudness and timing,
not about what is being said. Questions, answers, grades and earlier rounds, including one where VPU lost, are in
[`blind_tests/`](blind_tests/).

## Try it

Python 3.12. The demo draws its own video, so it needs no footage, account or API key.

```
pip install -r requirements.txt
python vpu/get_model.py        # optional: YAMNet, about 14 MB
python demo.py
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

## Built with

Python, NumPy, OpenCV, PyAV, ONNX Runtime, Pillow and [YAMNet](https://aihub.qualcomm.com/models/yamnet). Built with help from
Claude (Anthropic), which also did the question writing, reading and grading in the blind tests.

Test footage is not included because it belongs to its makers.
