"""What kind of sound is this? YAMNet (Qualcomm ONNX, float): 521 AudioSet class scores per 0.48 s of sound.

Front end = the YAMNet/VGGish standard: 16 kHz mono, 25 ms Hann window, 10 ms hop, |STFT| (512),
64 HTK mel bands 125-7500 Hz, log(mel + 0.001), 96-frame patches every 48 frames.
The model returns logits; `prob` turns them into 0-1. Classes are scored independently, so several can be high at once.

The model is not in this repository: run `python get_model.py` once to download it.

  python sound_kind.py VIDEO [VIDEO...]   -> top classes over the whole file, and timing"""
import csv
import os
import sys
import time
from collections import deque

import av
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, '..', 'models', 'yamnet')
MODEL = os.path.join(MODEL_DIR, 'yamnet.onnx')
with open(os.path.join(MODEL_DIR, 'yamnet_class_map.csv'), encoding='utf-8') as _f:
    NAMES = [row['display_name'] for row in csv.DictReader(_f)]
MUSIC = NAMES.index('Music')
SURE = .5                                   # a class counts as heard above this

SR = 16000
WINDOW, HOP, NFFT = 400, 160, 512           # samples: 25 ms, 10 ms, FFT size
FRAMES, FRAME_STEP = 96, 48                 # spectrum frames in one patch, and between patch starts
PATCH = WINDOW + (FRAMES - 1) * HOP         # samples one patch needs (0.975 s)
PATCH_STEP = FRAME_STEP * HOP               # samples between patch starts (0.48 s)
KEEP = 60                                   # seconds of scores a SoundTrack remembers


# ---------------------------------------------------------------- front end

def load(path):
    """mono sound of a file at 16 kHz"""
    container = av.open(path)
    resampler = av.AudioResampler('flt', 'mono', SR)
    chunks = [piece.to_ndarray().ravel()
              for frame in container.decode(audio=0) for piece in resampler.resample(frame)]
    container.close()
    return np.concatenate(chunks).astype(np.float32)


def hz2mel(hz):
    return 1127.0 * np.log(1.0 + hz / 700.0)


def mel_matrix(nbins=NFFT // 2 + 1, nmel=64, lo=125.0, hi=7500.0):
    """as vggish mel_features.spectrogram_to_mel_matrix"""
    bins = hz2mel(np.linspace(0.0, SR / 2, nbins))
    edges = np.linspace(hz2mel(lo), hz2mel(hi), nmel + 2)
    w = np.zeros((nbins, nmel))
    for i in range(nmel):
        left, centre, right = edges[i:i + 3]
        w[:, i] = np.maximum(0.0, np.minimum((bins - left) / (centre - left), (right - bins) / (right - centre)))
    w[0, :] = 0.0
    return w.astype(np.float32)


MEL = mel_matrix()
HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW)).astype(np.float32)     # periodic


def logmel(x):
    n = 1 + (len(x) - WINDOW) // HOP
    frames = np.lib.stride_tricks.as_strided(x, (n, WINDOW), (x.strides[0] * HOP, x.strides[0]))
    mag = np.abs(np.fft.rfft(frames * HANN, NFFT))
    return np.log(mag @ MEL + 0.001).astype(np.float32)


# ---------------------------------------------------------------- model

_session = None


def session():
    """the model, loaded on first use"""
    global _session
    if _session is None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        _session = ort.InferenceSession(MODEL, options)
    return _session


def scores(x):
    """logits, (patches, 521); patch k covers k*0.48 .. k*0.48+0.975 s"""
    mel = logmel(x)
    return np.array([session().run(None, {'audio': mel[None, None, s:s + FRAMES]})[0][0]
                     for s in range(0, len(mel) - FRAMES + 1, FRAME_STEP)])


def prob(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -30, 30)))


class SoundTrack:
    """Feed sound at any rate; each new 0.48 s patch is scored once.
    Patch times are seconds of sound fed so far (not wall clock), so skipped stretches don't shift them."""

    def __init__(self, sr):
        self.sr = sr
        self.buf = np.zeros(0, np.float32)                  # 16 kHz sound from the start of the next patch on
        self.count = 0                                      # patches scored so far
        self.patches = deque(maxlen=int(KEEP * SR / PATCH_STEP))    # the latest (start s, 521 probabilities)
        # libswresample, filtered: same numbers as decoding at 16 kHz. A plain np.interp aliased and flipped 13% of patches.
        self.resampler = av.AudioResampler('flt', 'mono', SR)

    def feed(self, samples):
        samples = np.ascontiguousarray(samples, np.float32)
        if not len(samples):
            return
        frame = av.AudioFrame.from_ndarray(samples[None, :], format='flt', layout='mono')
        frame.sample_rate = self.sr
        self.buf = np.r_[self.buf, *[piece.to_ndarray().ravel() for piece in self.resampler.resample(frame)]]
        while len(self.buf) >= PATCH:
            self.patches.append((self.count * PATCH_STEP / SR, prob(scores(self.buf[:PATCH])[0])))
            self.count += 1
            self.buf = self.buf[PATCH_STEP:]

    def between(self, t0, t1):
        """probabilities of the patches inside [t0, t1] s"""
        return [p for start, p in self.patches if start >= t0 - 1e-6 and start + PATCH / SR <= t1 + 1e-6]

    def music_share(self, t0, t1):
        """fraction of the patches inside [t0, t1] s that are music; None if there is no patch"""
        hits = [p[MUSIC] > SURE for p in self.between(t0, t1)]
        return sum(hits) / len(hits) if hits else None


if __name__ == '__main__':
    for path in sys.argv[1:]:
        x = load(path)
        began = time.perf_counter()
        S = scores(x)
        took = time.perf_counter() - began
        secs = len(x) / SR
        print(f'== {os.path.basename(path)}  {secs:.0f}s audio, {len(S)} patches, '
              f'{took * 1000 / len(S):.1f} ms/patch, {took / secs * 100:.2f}% of real time')
        mean = S.mean(0)
        print('  whole (logits): ' + ', '.join(f'{NAMES[i]} {mean[i]:.2f}' for i in np.argsort(-mean)[:6]))
