"""Live picture watcher: says what happens on screen as it happens. Keeps only the last seconds in memory; saves no video.

  python live_see.py screen SECONDS OUTDIR     only while an ALLOWED window is in front (Windows)
  python live_see.py VIDEO SECONDS OUTDIR      a video file, played at real speed

Writes OUTDIR/events.txt (one line per event) and OUTDIR/now.png (the last 10 s, two pictures a second, overwritten)."""
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

import see

ALLOWED = ('youtube', 'geometry dash', 'roblox')    # a window's title must contain one of these before it may be looked at
LOOKS = 12                  # looks per second
REMEMBER = 2.5              # seconds of small pictures kept for finding events
BEFORE, AFTER = 1.0, .3     # seconds of picture an event needs before it (or the old picture looks new) and after it
TILE, COLUMNS, TILES = (320, 180), 5, 20            # now.png


# ---------------------------------------------------------------- where pictures come from

def allowed_window():
    """handle of the window in front if its title is ALLOWED, else None"""
    import ctypes
    user32 = ctypes.windll.user32
    handle = user32.GetForegroundWindow()
    title = ctypes.create_unicode_buffer(300)
    user32.GetWindowTextW(handle, title, 300)
    if user32.IsIconic(handle) or not any(word in title.value.lower() for word in ALLOWED):
        return None
    return handle


def screen():
    """a function that returns the allowed window's picture, or None"""
    import ctypes
    from ctypes import wintypes
    from PIL import ImageGrab
    user32 = ctypes.windll.user32
    user32.SetProcessDPIAware()

    def grab():
        handle = allowed_window()
        if handle is None:
            return None
        r = wintypes.RECT()
        user32.GetWindowRect(handle, ctypes.byref(r))
        box = (max(0, r.left), max(0, r.top),
               min(user32.GetSystemMetrics(0), r.right), min(user32.GetSystemMetrics(1), r.bottom))
        return cv2.cvtColor(np.asarray(ImageGrab.grab(bbox=box)), cv2.COLOR_RGB2BGR)
    return grab


def video(path):
    """a function that returns the frame a viewer would be seeing now, or None at the end"""
    c = cv2.VideoCapture(path)
    fps = c.get(cv2.CAP_PROP_FPS)
    began = time.time()
    frame, read = None, 0

    def grab():
        nonlocal frame, read
        while read < int((time.time() - began) * fps) + 1:
            ok, frame = c.read()
            read += 1
            if not ok:
                return None
        return None if frame is None else frame.copy()
    return grab


# ---------------------------------------------------------------- watching

def tile(frame, size=TILE):
    """shrink to fit; other shapes (portrait, 4:3) get black bars instead of being squashed"""
    w, h = size
    fh, fw = frame.shape[:2]
    scale = min(w / fw, h / fh)
    a, b = round(fw * scale), round(fh * scale)
    if w - a <= 2 and h - b <= 2:
        return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w, 3), np.uint8)
    x, y = (w - a) // 2, (h - b) // 2
    out[y:y + b, x:x + a] = cv2.resize(frame, (a, b), interpolation=cv2.INTER_AREA)
    return out


def stamp(picture, words):
    cv2.putText(picture, words, (5, 17), 0, .5, (0, 0, 0), 4)
    cv2.putText(picture, words, (5, 17), 0, .5, (0, 255, 255), 1)


class Watcher:
    """One thread looks; `run` finds events in what it saw."""

    def __init__(self, grab, seconds, outdir, clock):
        self.grab, self.seconds, self.outdir, self.clock = grab, seconds, outdir, clock
        self.recent = deque()                   # (time, small picture) of the last REMEMBER seconds
        self.tiles = deque(maxlen=TILES)        # (time, tile) for now.png
        self.lock = threading.Lock()
        self.looks = 0
        self.watching = True

    def look(self):
        end = time.time() + self.seconds
        last_tile = 0
        while time.time() < end:
            began = time.time()
            frame = self.grab()
            t = (began + time.time()) / 2
            if frame is None:                   # nothing we may look at: forget, so the next window doesn't read as a cut
                with self.lock:
                    self.recent.clear()
                time.sleep(.3)
                continue
            with self.lock:
                self.recent.append((t, cv2.resize(frame, (see.W, see.H), interpolation=cv2.INTER_AREA)))
                while self.recent[0][0] < t - REMEMBER:
                    self.recent.popleft()
            self.looks += 1
            if t - last_tile >= .48:
                last_tile = t
                self.tiles.append((t, tile(frame)))
            time.sleep(max(0, 1 / LOOKS - (time.time() - began)))
        self.watching = False

    def new_events(self, after):
        """events later than `after` that have enough picture on both sides to be judged"""
        with self.lock:
            seen = list(self.recent)
        if len(seen) < 10:
            return []
        T = np.array([t for t, _ in seen])
        F = np.stack([f for _, f in seen])
        fps = (len(T) - 1) / (T[-1] - T[0])
        out = []
        for e in see.events(T, F, fps):
            if max(after + .15, T[0] + BEFORE) < e['t'] <= T[-1] - AFTER:
                after = e['t']
                out.append(e)
        return out

    def draw(self):
        """now.png: the last 10 seconds"""
        tiles = []
        for t, picture in list(self.tiles):
            tiles.append(picture.copy())
            stamp(tiles[-1], self.clock(t))
        while len(tiles) % COLUMNS:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
        cv2.imwrite(f'{self.outdir}/tmp.png', np.vstack(rows))
        try:
            os.replace(f'{self.outdir}/tmp.png', f'{self.outdir}/now.png')
        except PermissionError:
            pass                                # being read right now; the next one will do

    def run(self):
        """watch until the time is up; returns looks per second"""
        os.makedirs(self.outdir, exist_ok=True)
        last_event = time.time()
        drawn = 0
        threading.Thread(target=self.look, daemon=True).start()
        with open(f'{self.outdir}/events.txt', 'w', encoding='utf-8', buffering=1) as log:
            while self.watching:
                time.sleep(.1)
                for e in self.new_events(last_event):
                    last_event = e['t']
                    line = f"{self.clock(e['t'])} {see.words(e)}"
                    log.write(line + '\n')
                    print(line, flush=True)
                if self.tiles and self.tiles[-1][0] > drawn:
                    drawn = self.tiles[-1][0]
                    self.draw()
        return self.looks / self.seconds


def wall_clock(t):
    return time.strftime('%H:%M:%S', time.localtime(t)) + f'.{int(t % 1 * 10)}'


def watch_video(path, seconds, outdir):
    began = time.time()
    return Watcher(video(path), seconds, outdir, lambda t: f'{t - began:.2f}').run()


if __name__ == '__main__':
    source, seconds, outdir = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    if source == 'screen':
        looks = Watcher(screen(), seconds, outdir, wall_clock).run()
    else:
        looks = watch_video(source, seconds, outdir)
    print(f'stopped; looked {looks:.1f} times a second')
