"""Picture events: cuts, flashes and things that appear, with time, place and colour.

One law, no game or genre rules: a spot is NEW if its colour is outside everything that was near it a moment ago.
Things that only moved are still near, so they don't count.

  python see.py VIDEO [T0 T1]"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

W, H, FPS = 160, 90, 15         # pictures are compared this small, this often
NEW = 40                        # colour difference (0-255) that counts as new
AREA = .01                      # share of the screen that must be new


# ---------------------------------------------------------------- reading video

def load(path, t0, t1, workers=8):
    """(times, small pictures, pictures per second)"""
    video = cv2.VideoCapture(path)
    fps = video.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / FPS))
    first, last = round(t0 * fps), min(round(t1 * fps), int(video.get(cv2.CAP_PROP_FRAME_COUNT)))
    size = max(step, -(-(last - first) // (step * workers)) * step)      # frames per worker, a whole number of steps

    def part(start):
        c = cv2.VideoCapture(path)
        c.set(cv2.CAP_PROP_POS_FRAMES, start)
        out = []
        for i in range(start, min(start + size, last)):
            if not c.grab():
                break
            if (i - start) % step == 0:
                out.append((i / fps, cv2.resize(c.retrieve()[1], (W, H), interpolation=cv2.INTER_AREA)))
        return out

    with ThreadPoolExecutor(workers) as pool:
        found = [x for piece in pool.map(part, range(first, last, size)) for x in piece]
    return np.array([t for t, _ in found]), np.stack([f for _, f in found]), fps / step


# ---------------------------------------------------------------- what is new

def _flow():
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)


def _gray(picture):
    return cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)


def novelty(F, fps, thr=NEW, area=AREA, reach=2, span=.27, workers=8):
    """How far each spot's colour is outside what the picture shows there at other moments, once motion is undone.
      new   against the moments up to `span` s before
      gone  new AND also unlike `span` s after (so it did not stay)
    Looking as far back as ahead matters: otherwise the normal picture returning after a flash looks new."""
    n, h, w = F.shape[:3]
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    nearby = np.ones((2 * reach + 1,) * 2, np.uint8)
    gray = [_gray(f) for f in F]
    far = max(1, round(span * fps))
    lags = sorted({1, max(1, round(span * fps / 2)), far})
    new = np.zeros((n, h, w), np.float32)
    gone = np.zeros((n, h, w), np.float32)

    def part(indices):
        flow_of = _flow()

        def unlike(i, j):
            """picture i against picture j: distance outside the range of colours near each spot"""
            flow = flow_of.calc(gray[i], gray[j], None)
            x, y = gx + flow[..., 0], gy + flow[..., 1]
            moved = cv2.remap(F[j], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            above = cv2.subtract(F[i], cv2.dilate(moved, nearby))
            below = cv2.subtract(cv2.erode(moved, nearby), F[i])
            d = cv2.max(above, below).max(2)
            d[(x < 0) | (y < 0) | (x > w - 1) | (y > h - 1)] = 0        # came from off screen: can't tell
            return d

        for i in indices:
            if i == 0:
                continue
            d = unlike(i, i - 1)
            if (d > thr).mean() >= area:                                # almost nothing new: skip the slower comparisons
                for lag in lags[1:]:
                    if i - lag >= 0:
                        d = np.minimum(d, unlike(i, i - lag))
                if i + far < n:
                    gone[i] = np.minimum(d, unlike(i, i + far))
            new[i] = d

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(part, [np.arange(s, n, workers) for s in range(workers)]))
    return new, gone


def view_was_still(F, i, limit=1.0):
    """did the camera stand still over the 4 pictures before i? (median movement under `limit` pixels)"""
    if i < 4:
        return False
    flow_of = _flow()
    a, b, c = (_gray(F[j]) for j in (i - 4, i - 2, i - 1))
    return all(np.median(np.hypot(*cv2.split(flow_of.calc(p, q, None)))) < limit for p, q in ((a, b), (b, c)))


def change_outside(F, i, box):
    """mean colour change outside the box, 2 pictures either side of i"""
    x, y, w, h = box
    outside = np.ones(F.shape[1:3], bool)
    outside[y:y + h, x:x + w] = False
    before, after = F[max(0, i - 2)].astype(int), F[min(len(F) - 1, i + 2)].astype(int)
    return float(np.abs(before - after).max(2)[outside].mean())


def events(T, F, fps, thr=NEW, times=6, area=AREA):
    """[{t, kind, x, y, w, h, share, c}]. A moment counts when over `area` of the screen is new: the most within 0.15 s, and
    `times` the usual of the 2 s around it. Then:
      over half the screen, and stays       scene change
      over half the screen, and soon gone   screen flash
      less, and soon gone                   flash
      less, and stays                       appear, but only a whole box inside the picture while the camera stood still
                                            (a turning camera reveals new things too). If the picture around the box
                                            changed as well, it was a cut after all."""
    new, gone = novelty(F, fps, thr, area)
    new_share = (new > thr).mean((1, 2))
    gone_share = (gone > thr).mean((1, 2))
    near = max(1, round(.15 * fps))
    around = max(2, round(fps))
    out = []
    for i in range(1, len(new_share)):
        share = new_share[i]
        earlier = new_share[max(0, i - near):i]
        is_peak = share >= new_share[max(0, i - near):i + near + 1].max() and not (earlier == share).any()
        unusual = share >= times * np.median(new_share[max(0, i - around):i + around + 1])
        if share < area or not is_peak or not unusual:
            continue

        mask = new[i] > thr
        wide = (cv2.resize(mask.astype(np.float32), (8, 5), interpolation=cv2.INTER_AREA) > .1).mean() >= .5
        went = gone_share[i] >= .5 * share

        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, label, stats, centre = cv2.connectedComponentsWithStats(closed)
        if count < 2:
            continue
        main = 1 + int(np.argmax([new[i][label == k].sum() for k in range(1, count)]))
        spot = (label == main) & mask
        x, y, w, h = box = stats[main][:4]
        inside = x > 0 and y > 0 and x + w < W and y + h < H
        if not (wide or went or (inside and w * h >= .05 * W * H and view_was_still(F, i))):
            continue

        if went:
            kind = 'screen flash' if wide else 'flash'
        else:
            kind = 'scene change' if wide or change_outside(F, i, box) > 32 else 'appear'
        strongest = spot & (new[i] >= np.percentile(new[i][spot], 75))  # a whole region's mean would mix in background
        out.append(dict(t=float(T[i]), kind=kind, x=centre[main][0] / W, y=centre[main][1] / H, w=w / W, h=h / H,
                        share=float(share), c=F[i][strongest].mean(0)))
    return out


def slow_changes(T, F, fps, found, step=.4, thr=NEW):
    """fades and wipes: the same rule on pictures `step` s apart, where no sudden scene change is listed"""
    k = max(1, round(step * fps))
    G, t = F[::k], T[::k]
    share = (novelty(G, 1 / step, thr)[0] > thr).mean((1, 2))
    cuts = [e['t'] for e in found if e['kind'] == 'scene change']
    return [dict(t=float(t[i] - step / 2), kind='scene change') for i in range(1, len(G))
            if share[i] >= .5 and share[i] >= share[i - 1:i + 2].max()
            and min([abs(t[i] - u) for u in cuts] or [9]) > step + .3]


# ---------------------------------------------------------------- words

HUES = ((8, 'red'), (22, 'orange'), (34, 'yellow'), (85, 'green'), (100, 'cyan'), (130, 'blue'), (165, 'purple'), (181, 'red'))


def colour(bgr):
    h, s, v = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
    if v < 50:
        return 'black'
    if s < 50:
        return 'white' if v > 190 else 'grey'
    return ('dark ' if v < 110 else '') + next(name for limit, name in HUES if h <= limit)


def words(e):
    """'cut', 'cut black', 'appear 0.50,0.40 blue', 'flash 0.20,0.80 white' (place = 0-1 across, down)"""
    if e['kind'] == 'scene change':
        name = colour(e['c']) if 'c' in e else ''
        return 'cut ' + name if name in ('black', 'white') else 'cut'    # named only when it cut to a blank screen
    return f"{e['kind']} {e['x']:.2f},{e['y']:.2f} {colour(e['c'])}"


def find(path, t0=0, t1=1e9):
    T, F, fps = load(path, t0, t1)
    if len(T) < 2:
        return []
    found = events(T, F, fps)
    return sorted(found + slow_changes(T, F, fps, found), key=lambda e: e['t'])


if __name__ == '__main__':
    t0, t1 = (float(v) for v in sys.argv[2:4]) if len(sys.argv) > 3 else (0, 1e9)
    began = time.time()
    for e in find(sys.argv[1], t0, t1):
        print(f"{e['t']:6.2f}  {words(e)}")
    print(f'({time.time() - began:.1f} s)')
