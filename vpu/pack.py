"""Turn a processed clip (clip.py) into a small pack an LLM can read: sheets of time-stamped pictures plus notes.

  python pack.py CLIPDIR OUTDIR [BUDGET=3000]      BUDGET = tokens for the whole pack

The rule ("VPU5" in blind_tests/): the notes go in first, the rest of the budget buys small pictures spread evenly over the
clip, and a picture that looks the same as the one before it is skipped."""
import glob
import math
import os
import re
import sys

import cv2
import numpy as np

TILE_W, TILE_H, COLUMNS, PER_SHEET = 240, 135, 5, 20
SAME = 3                        # mean difference (0-255, at 64x36) under which two pictures look the same
LEGEND = ('KEY (s = seconds): cut = new shot (black/white = to a blank screen); appear x,y = something new stays (0-1 across, down); '
          'flash = brief spot; ~ = sound over that span: level, mix, up/down, hits/s, a band that moved alone; silence Ns; '
          'bpm, DROP/build/quiet/settles = music (only given when there is a beat).\n')


# ---------------------------------------------------------------- tokens

def image_tokens(w, h):
    return math.ceil(w / 28) * math.ceil(h / 28)


def text_tokens(text):
    return round(len(text) / 3.5)


def sheet_tokens(count):
    """cost of `count` pictures laid out in sheets (a part-filled sheet still pays for its full rows)"""
    total = 0
    for i in range(0, count, PER_SHEET):
        n = min(PER_SHEET, count - i)
        total += image_tokens(min(COLUMNS, n) * TILE_W, math.ceil(n / COLUMNS) * TILE_H)
    return total


TILE_TOKENS = sheet_tokens(PER_SHEET) / PER_SHEET


# ---------------------------------------------------------------- notes

LEVEL_LINE = re.compile(r'\s*([\d.]+)\s+~ (\w+) (\w+)(?: up| down)? (\d+)/s\s*$')


def merge_levels(sound):
    """'4 ~ loud full 5/s', '6 ~ loud full 7/s' -> '4-8 ~ loud full 5-7/s'. Every other line keeps its own time."""
    out = []
    run = None                                              # [(level, mix), first time, last time, hits per line]

    def close():
        if not run:
            return
        (level, mix), first, last, hits = run
        low, high = min(hits), max(hits)
        when = f'{first:g}-{last + 2:g}' if last > first else f'{first:g}'      # each line covers 2 s
        rate = f'{low}-{high}' if low != high else f'{low}'
        out.append(f'{when} ~ {level} {mix} {rate}/s')

    for line in sound.splitlines():
        m = LEVEL_LINE.match(line)
        if not m:
            close()
            run = None
            out.append(' '.join(line.split()))
            continue
        t, kind, hits = float(m[1]), (m[2], m[3]), int(m[4])
        if run and run[0] == kind and t - run[2] <= 2.01:
            run[2] = t
            run[3].append(hits)
        else:
            close()
            run = [kind, t, t, [hits]]
    close()
    return '\n'.join(out) + '\n'


def notes(clip):
    with open(f'{clip}/events.txt', encoding='utf-8') as f:
        events = [line for line in f if line[:1].isdigit()]
    with open(f'{clip}/sound.txt', encoding='utf-8') as f:
        sound = merge_levels(f.read())
    return LEGEND + 'PICTURE EVENTS (seconds):\n' + ''.join(events) + '\nSOUND (seconds):\n' + sound


# ---------------------------------------------------------------- pictures

def pick_even(items, count):
    if count >= len(items):
        return items
    return [items[round(i * (len(items) - 1) / max(1, count - 1))] for i in range(count)]


def choose(frames, tokens):
    """as many evenly spread, different-looking frames as the tokens allow"""
    look = {f: cv2.resize(cv2.imread(f[1]), (64, 36)).astype(np.int16) for f in frames}

    def different(picked):
        out = []
        for f in picked:
            if not out or np.abs(look[f] - look[out[-1]]).mean() >= SAME:
                out.append(f)
        return out

    want = int(tokens // TILE_TOKENS)
    tried = want
    chosen = different(pick_even(frames, tried))
    while len(chosen) < want and tried < len(frames):       # some were skipped: try a finer spread to fill the budget
        tried += 2
        chosen = different(pick_even(frames, tried))
    chosen = pick_even(chosen, want)
    while chosen and sheet_tokens(len(chosen)) > tokens:
        chosen = pick_even(chosen, len(chosen) - 1)
    return chosen


def draw_sheets(frames, outdir):
    for i in range(0, len(frames), PER_SHEET):
        group = frames[i:i + PER_SHEET]
        sheet = np.zeros((math.ceil(len(group) / COLUMNS) * TILE_H, min(COLUMNS, len(group)) * TILE_W, 3), np.uint8)
        for j, (t, path) in enumerate(group):
            picture = cv2.resize(cv2.imread(path), (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
            cv2.putText(picture, f'{t:.1f}s', (4, 18), 0, .45, (0, 0, 0), 3)
            cv2.putText(picture, f'{t:.1f}s', (4, 18), 0, .45, (255, 255, 255), 1)
            y, x = j // COLUMNS * TILE_H, j % COLUMNS * TILE_W
            sheet[y:y + TILE_H, x:x + TILE_W] = picture
        cv2.imwrite(f'{outdir}/sheet{i // PER_SHEET + 1}.png', sheet)


def pack(clip, outdir, budget=3000):
    """writes OUTDIR/sheetN.png and notes.txt; returns (pictures, tokens)"""
    text = notes(clip)
    frames = sorted((float(os.path.basename(p)[:-4]), p) for p in glob.glob(f'{clip}/frames/*.jpg'))
    chosen = choose(frames, budget - text_tokens(text))
    os.makedirs(outdir, exist_ok=True)
    for old in glob.glob(f'{outdir}/sheet*.png'):
        os.remove(old)
    draw_sheets(chosen, outdir)
    with open(f'{outdir}/notes.txt', 'w', encoding='utf-8') as f:
        f.write(text)
    return len(chosen), sheet_tokens(len(chosen)) + text_tokens(text)


if __name__ == '__main__':
    pictures, tokens = pack(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3000)
    print(f'{pictures} pictures, about {tokens} tokens -> {sys.argv[2]}')
