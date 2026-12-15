"""Make a short film of the demo: the video on the left, the VPU's notes appearing on the right as it writes them.

  python demo.py && python demo_video.py        -> demo/vpu-demo.mp4"""
import os
import sys

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import demo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'vpu'))
W, H, FPS = 1280, 720, 30
INTRO, OUTRO = 4, 8                 # seconds
INK, DIM, GOLD, BLUE, PAPER = '#f1f5f9', '#94a3b8', '#ffc300', '#7dd3fc', '#0f172a'


def font(size, bold=False):
    for name in (('segoeuib.ttf', 'DejaVuSans-Bold.ttf') if bold else ('segoeui.ttf', 'DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


BIG, MID, SMALL = font(60, True), font(28, True), font(24)


def timed_lines(path):
    """[(time, words)] of a notes file"""
    with open(path, encoding='utf-8') as f:
        rows = [line.split(None, 1) for line in f if line.strip()]
    return sorted((float(t), words.strip()) for t, words in rows)


def blank():
    im = Image.new('RGB', (W, H), PAPER)
    return im, ImageDraw.Draw(im)


def intro():
    im, d = blank()
    d.text((80, 230), 'VPU', font=BIG, fill=GOLD)
    d.text((80, 310), 'Eyes and ears for an LLM', font=BIG, fill=INK)
    d.text((80, 410), 'It watches a video and writes short notes a language model can read.', font=SMALL, fill=DIM)
    return im


def watching(t, events, sounds):
    im, d = blank()
    im.paste(Image.fromarray(demo.picture(t)).resize((720, 405)), (40, 150))
    d.text((40, 100), f'The video   {t:4.1f} s', font=MID, fill=INK)
    for x, title, colour, lines in ((800, 'What it saw', GOLD, events), (800, 'What it heard', BLUE, sounds)):
        y = 100 if title == 'What it saw' else 390
        d.text((x, y), title, font=MID, fill=colour)
        for i, (when, words) in enumerate([row for row in lines if row[0] <= t][-6:]):
            d.text((x, y + 44 + 34 * i), f'{when:5.1f}  {words}', font=SMALL, fill=INK)
    return im


def outro(tokens, pictures):
    im, d = blank()
    sheet = Image.open(os.path.join(HERE, 'demo', 'pack', 'sheet1.png'))
    d.text((40, 60), 'What the language model gets', font=MID, fill=GOLD)
    im.paste(sheet, (40, 120))
    d.text((40, 430), f'{pictures} pictures and the notes: about {tokens} tokens for {demo.SECONDS} seconds of video.', font=SMALL, fill=INK)
    d.text((40, 480), 'github.com/yclobb/visual-processing-unit', font=SMALL, fill=DIM)
    return im


def main():
    import pack
    clip = os.path.join(HERE, 'demo', 'clip')
    events = timed_lines(os.path.join(clip, 'events.txt'))
    sounds = [row for row in timed_lines(os.path.join(clip, 'sound.txt'))]
    pictures, tokens = pack.pack(clip, os.path.join(HERE, 'demo', 'pack'))
    first, last = intro(), outro(tokens, pictures)
    with av.open(os.path.join(HERE, 'demo', 'vpu-demo.mp4'), 'w') as out:
        video = out.add_stream('libx264', rate=FPS)
        video.width, video.height, video.pix_fmt = W, H, 'yuv420p'
        audio = out.add_stream('aac', rate=demo.SR)
        audio.layout = 'mono'
        for i in range((INTRO + demo.SECONDS + OUTRO) * FPS):
            t = i / FPS - INTRO
            im = first if t < 0 else last if t >= demo.SECONDS else watching(t, events, sounds)
            out.mux(video.encode(av.VideoFrame.from_image(im)))
        out.mux(video.encode())
        quiet = np.zeros(INTRO * demo.SR, np.float32), np.zeros(OUTRO * demo.SR, np.float32)
        sound = np.concatenate([quiet[0], demo.soundtrack() * .6, quiet[1]]).astype(np.float32)
        for i in range(0, len(sound), 1024):
            frame = av.AudioFrame.from_ndarray(sound[None, i:i + 1024], format='fltp', layout='mono')
            frame.sample_rate, frame.pts = demo.SR, i
            out.mux(audio.encode(frame))
        out.mux(audio.encode())
    print('demo/vpu-demo.mp4')


if __name__ == '__main__':
    main()
