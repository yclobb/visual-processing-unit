"""Run one recorded video through the VPU, as if it were being watched live.

  python clip.py VIDEO OUTDIR [SECONDS]

OUTDIR/events.txt   what happened in the picture (live_see.py, so this takes as long as the video)
OUTDIR/sound.txt    what happened in the sound (live_hear.py)
OUTDIR/frames/      two small pictures a second, named by their time"""
import os
import sys

import cv2

import live_hear
import live_see


def to_mp4(source, target, max_width=854):
    """constant 30 fps copy; browser recordings (.webm) have no index and a wrong frame rate"""
    c = cv2.VideoCapture(source)
    writer, written = None, 0
    while True:
        ok, f = c.read()
        if not ok:
            break
        if f.shape[1] > max_width:
            f = cv2.resize(f, (max_width, round(max_width * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*'mp4v'), 30, (f.shape[1], f.shape[0]))
        t = c.get(cv2.CAP_PROP_POS_MSEC) / 1000
        while written / 30 <= t:
            writer.write(f)
            written += 1
    if writer is None:
        raise SystemExit(f'cannot read {source}')
    writer.release()


def save_frames(path, folder, seconds):
    os.makedirs(folder, exist_ok=True)
    c = cv2.VideoCapture(path)
    due = 0.0
    while True:
        ok, f = c.read()
        t = c.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or t > seconds:
            break
        if t >= due:
            small = cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f'{folder}/{t:07.2f}.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 90])
            due += .5


def length(path):
    c = cv2.VideoCapture(path)
    if not c.isOpened():
        raise SystemExit(f'cannot read {path}')
    return c.get(cv2.CAP_PROP_FRAME_COUNT) / c.get(cv2.CAP_PROP_FPS)


def process(source, outdir, seconds=None):
    os.makedirs(outdir, exist_ok=True)
    path = source
    if not source.lower().endswith('.mp4'):
        path = f'{outdir}/video.mp4'
        to_mp4(source, path)
    seconds = min(seconds or 1e9, length(path))
    save_frames(path, f'{outdir}/frames', seconds)
    with open(f'{outdir}/sound.txt', 'w', encoding='utf-8') as f:
        f.writelines(f'{t:6.1f}  {words}\n' for t, words in live_hear.file_lines(source, seconds))
    live_see.watch_video(path, seconds, outdir)


if __name__ == '__main__':
    process(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else None)
