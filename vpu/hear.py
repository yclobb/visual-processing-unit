"""Sound layer (AL) for the VPU: what the music and sound are doing, as text, so Claude can 'hear' a video.

Finds tempo + beat times, key, sections (quiet / build / drop / break / main), sudden hits and silences.
Standard methods, no game rules:
  onsets         spectral flux
  tempo          autocorrelation with a log-normal prior around 120 BPM (as librosa)
  beats          dynamic programming (Ellis 2007)
  key            Krumhansl profiles
  section edges  checkerboard on the bar self-similarity (Foote 2000)

  python hear.py FILE [T0 T1]      FILE = any video or audio PyAV can open"""
import sys
import time

import av
import numpy as np

SR = 22050          # samples per second
HOP = 256           # samples between spectrum frames
N = 2048            # samples per spectrum frame
FPS = SR / HOP      # spectrum frames per second

NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])    # Krumhansl major
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])    # Krumhansl minor
BANDS = {'bass': (30, 150), 'low': (150, 500), 'lead': (500, 4000), 'high': (5000, 11000)}  # Hz


# ---------------------------------------------------------------- audio in, spectrum out

def load(path, t0=0, t1=None):
    """mono sound of FILE at SR, from t0 to t1 seconds"""
    container = av.open(path)
    stream = container.streams.audio[0]
    resampler = av.AudioResampler('flt', 'mono', SR)
    if t0:
        container.seek(int(t0 / stream.time_base), stream=stream)
    chunks = []                                             # (frame time, samples)
    for frame in container.decode(stream):
        t = float(frame.pts * stream.time_base) if frame.pts is not None else 0
        if t1 is not None and t > t1:
            break
        for piece in resampler.resample(frame):
            chunks.append((t, piece.to_ndarray().ravel()))
    x = np.concatenate([samples for _, samples in chunks])
    start = chunks[0][0] if chunks else 0
    x = x[max(0, int((t0 - start) * SR)):]                  # a seek lands a little early
    return x[:int((t1 - t0) * SR)] if t1 else x


def spec(x):
    """magnitude spectrum: (frames x bins, the Hz of each bin)"""
    x = np.r_[np.zeros(N // 2), x, np.zeros(N // 2)]
    frames = np.lib.stride_tricks.sliding_window_view(x, N)[::HOP] * np.hanning(N)
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32), np.fft.rfftfreq(N, 1 / SR)


def band(S, f):
    """energy per frame in each of BANDS"""
    return {name: (S[:, (f >= lo) & (f < hi)] ** 2).sum(1) for name, (lo, hi) in BANDS.items()}


# ---------------------------------------------------------------- onsets, tempo, beats, key

def flux(S, f, lo=30, hi=11000):
    """onset strength per frame: how much the spectrum rose, minus its 1-s average, in standard deviations"""
    m = (f >= lo) & (f < hi)
    L = np.log1p(100 * S[:, m])
    d = np.r_[0, np.maximum(np.diff(L, axis=0), 0).sum(1)]
    d -= np.convolve(d, np.ones(int(FPS)) / int(FPS), 'same')
    d = np.maximum(d, 0)
    return d / (d.std() + 1e-9)


def autocorr(o):
    """autocorrelation at lags 0, 1, 2... frames, 1 at lag 0"""
    ac = np.correlate(o, o, 'full')[len(o) - 1:]
    ac /= ac[0] + 1e-9
    return ac


def tempo(o):
    ac = autocorr(o)
    bpm = np.arange(60, 200.01, .05)
    lag = 60 * FPS / bpm

    def at(l):                                              # ac between two whole lags
        i = np.floor(l).astype(int)
        w = l - i
        return ac[i] * (1 - w) + ac[i + 1] * w

    score = at(lag) + .5 * at(2 * lag) + .25 * at(4 * lag) * (4 * lag < len(ac) - 2)
    score *= np.exp(-.5 * (np.log2(bpm / 120) / 1.0) ** 2)
    return float(bpm[np.argmax(score)])


def beats(o, bpm, tight=400):
    """beat times (s): the chain of onsets that is both strong and evenly spaced"""
    period = 60 * FPS / bpm
    n = len(o)
    nearest, farthest = int(round(period / 2)), int(round(2 * period))
    score = o.copy()
    back = -np.ones(n, int)                                 # previous beat on the best chain
    for i in range(nearest, n):
        j = np.arange(max(0, i - farthest), i - nearest + 1)
        if len(j) == 0:
            continue
        v = score[j] - tight * np.log((i - j) / period) ** 2
        k = np.argmax(v)
        score[i] = o[i] + v[k]
        back[i] = j[k]
    i = int(np.argmax(score[-int(period):]) + n - int(period))
    chain = []
    while i >= 0:
        chain.append(i)
        i = back[i]
    return np.array(chain[::-1]) / FPS


def key(S, f):
    """('A minor', fit -1..1). The fit says how well the notes match a key, NOT that this is music."""
    m = (f > 150) & (f < 2500)                              # above 150 Hz a bin is narrower than a semitone
    note = np.round(69 + 12 * np.log2(f[m] / 440)).astype(int) % 12
    energy = np.log1p(10 * S[:, m] / (S[:, m].max() + 1e-9)).sum(0)
    chroma = np.array([energy[note == p].mean() for p in range(12)])    # averaged, so no note gains from having more bins
    fits = [(np.corrcoef(np.roll(profile, t), chroma)[0, 1], t, mode)
            for t in range(12) for profile, mode in ((MAJ, 'major'), (MIN, 'minor'))]
    fit, tonic, mode = max(fits)
    return f'{NOTES[tonic]} {mode}', float(fit)


# ---------------------------------------------------------------- sections

def _bar_features(bars, E, o):
    """per bar: dB of each band, then mean onset strength"""
    ix = (bars * FPS).astype(int)
    return np.array([[10 * np.log10(E[k][a:b].mean() + 1e-12) for k in BANDS] + [o[a:b].mean()]
                     for a, b in zip(ix[:-1], ix[1:])])


def _edges(F, w=4):
    """bar numbers where the sound changes: peaks of the checkerboard novelty, w bars each side"""
    Z = (F - F.mean(0)) / (F.std(0) + 1e-9)
    D = -np.linalg.norm(Z[:, None] - Z[None], axis=2)
    n = len(F)
    nov = np.zeros(n)
    for i in range(w, n - w + 1):
        within = D[i - w:i, i - w:i].mean() + D[i:i + w, i:i + w].mean()
        across = D[i - w:i, i:i + w].mean()
        nov[i] = within - 2 * across
    peaks = [i for i in range(1, n)
             if nov[i] > 0 and nov[i] == nov[max(0, i - 2):i + 3].max() and nov[i] > .5 * np.percentile(nov, 90)]
    return [0] + peaks + [n]


def _label(L, edges, bars):
    """name each stretch between edges by its level against the song's loud parts"""
    ref = np.percentile(L, 90, axis=0)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = L[a:b].mean(0) - ref                            # bass, low, lead, high
        loud = m.mean()
        rise = np.polyfit(np.arange(b - a), L[a:b].mean(1), 1)[0] if b - a > 2 else 0
        if loud < -12:
            kind = 'quiet'
        elif m[0] > -4 and m[2] > -5 and loud > -5:
            kind = 'drop'
        elif rise > 1:
            kind = 'build'
        elif m[0] < -8:
            kind = 'break'
        else:
            kind = 'main'
        if kind == 'drop':                                  # a rise that levels off: the rise is the build, the drop starts at the plateau
            lh = L[a:b, 2:4].mean(1)
            top = np.median(lh[len(lh) // 2:])
            k0 = next((i for i in range(len(lh)) if lh[i] >= top - 1), 0)
            if k0 >= 1 and top - lh[0] >= 2:
                out.append(dict(t0=float(bars[a]), t1=float(bars[a + k0]), kind='build', loud=float(loud)))
                a += k0
        out.append(dict(t0=float(bars[a]), t1=float(bars[min(b, len(bars) - 1)]), kind=kind, loud=float(loud)))
    return out


def _refine(out, B, E):
    """move section starts from bar accuracy to beat accuracy (changes `out` in place)"""
    db = np.stack([10 * np.log10(E[k] + 1e-12) for k in BANDS], 1)
    ix = (B * FPS).astype(int)
    G = np.array([db[a:c].mean(0) for a, c in zip(ix[:-1], ix[1:])]) if len(ix) > 1 else np.zeros((0, 4))

    def change(c):                                          # how different the 4 beats after beat c are from the 4 before
        return np.linalg.norm(G[c:c + 4].mean(0) - G[c - 4:c].mean(0)) if 4 <= c <= len(G) - 4 else 0

    def beat_at(t):
        return int(np.argmin(np.abs(B - t)))

    for q in out[1:]:                                       # the biggest change within a bar of the edge
        j = beat_at(q['t0'])
        near = range(max(4, j - 4), min(len(G) - 4, j + 5))
        if near:
            q['t0'] = float(B[max(near, key=change)])
    for k in range(len(out) - 1, -1, -1):                   # a bigger change in a drop's first 3 bars = that is where it really drops
        q = out[k]
        if q['kind'] != 'drop':
            continue
        j = beat_at(q['t0'])
        c = max(range(j, min(len(G) - 4, j + 13)), key=change, default=j)
        if c > j and change(c) > change(j):
            out.insert(k, dict(t0=q['t0'], t1=float(B[c]), kind='build', loud=q['loud']))
            q['t0'] = float(B[c])


def _join(out):
    """close the gaps, then make two touching sections of the same kind one (changes `out` in place)"""
    for a, b in zip(out[:-1], out[1:]):
        a['t1'] = b['t0']
    for i in range(len(out) - 1, 0, -1):
        if out[i]['kind'] == out[i - 1]['kind']:
            out[i - 1]['t1'] = out[i]['t1']
            del out[i]


def sections(B, S, f, o):
    """([{t0, t1, kind, loud}], bar times). A bar = 4 beats; fewer than 6 bars = no sections."""
    E = band(S, f)
    bars = B[::4]
    if len(bars) < 6:
        return [], bars
    F = _bar_features(bars, E, o)
    out = _label(F[:, :4], _edges(F), bars)
    _refine(out, B, E)
    _join(out)
    return out, bars


# ---------------------------------------------------------------- hits and silences

def hits(S, f, B):
    """sudden sounds (s): an onset far louder than anything in the last 4 s (impacts, crashes, stops)"""
    o = flux(S, f)
    out = []
    for i in range(1, len(o) - 1):
        past = o[max(0, i - int(4 * FPS)):max(0, i - 4)]
        is_peak = o[i] == o[max(0, i - 8):i + 9].max()
        if is_peak and len(past) > FPS and o[i] > 1.5 * past.max():
            out.append(i / FPS)
    return out


def silence(x):
    """[(start, end)] of every stretch of at least 0.5 s under 3% of the loud level"""
    rms = np.sqrt(np.convolve(x ** 2, np.ones(SR // 10) / (SR // 10), 'same'))[::SR // 20]     # 20 values a second
    quiet = rms < max(1e-4, .03 * np.percentile(rms, 95))
    out = []
    i = 0
    while i < len(quiet):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < len(quiet) and quiet[j]:
            j += 1
        if j - i >= 10:
            out.append((i / 20, j / 20))
        i = j
    return out


# ---------------------------------------------------------------- everything together

def listen(x):
    S, f = spec(x)
    o = flux(S, f)
    bpm = tempo(o)
    B = beats(o, bpm)
    name, fit = key(S, f)
    secs, _ = sections(B, S, f, o)
    return dict(bpm=bpm, beats=B, key=name, key_sure=fit, sections=secs, hits=hits(S, f, B), silence=silence(x))


def text(r, t0=0):
    def s(t):
        return f'{t + t0:.1f}'

    first = s(r['beats'][0]) if len(r['beats']) else '-'
    secs = ', '.join(f"{s(q['t0'])}-{s(q['t1'])} {q['kind']}" for q in r['sections'])
    hit = ', '.join(s(t) for t in r['hits'][:40]) or 'none'
    silent = ', '.join(f'{s(a)}-{s(b)}' for a, b in r['silence']) or 'none'
    return '\n'.join([
        f"music: {r['bpm']:.0f} BPM, {r['key']} (key fit {r['key_sure']:.2f}); beats every {60 / r['bpm']:.2f} s, first at {first}",
        'sections (s): ' + secs,
        'sudden hits (s): ' + hit,
        'silent (s): ' + silent])


if __name__ == '__main__':
    t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0
    t1 = float(sys.argv[3]) if len(sys.argv) > 3 else None
    began = time.time()
    x = load(sys.argv[1], t0, t1)
    print(text(listen(x), t0))
    print(f'({len(x) / SR:.0f} s of sound in {time.time() - began:.1f} s)')
