"""Try the VPU without any footage: draws a 24 s video with its own soundtrack, runs it through the pipeline, prints the notes.

  python demo.py            -> demo/video.mp4, demo/pack/sheet1.png ..., demo/pack/notes.txt

What is really in the video is written down in TRUTH, so you can check the notes against it."""
import os
import sys

import av
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'vpu'))

FPS, SR, SECONDS = 30, 44100, 24
W, H = 640, 360
TRUTH = ['7.0 s   cut from a hillside to a night city',
         '11.0 s  a white spot flashes, upper right',
         '14.0 s  a yellow box appears on the left and stays',
         '17.0 s  cut to black; the music stops for 2 s',
         '19.0 s  cut to a sunset; the music comes back',
         '0-24 s  120 bpm']


def picture(t):
    """the frame at t seconds"""
    if t < 7:
        im = Image.new('RGB', (W, H), '#8ecae6')
        d = ImageDraw.Draw(im)
        d.ellipse((470, 40, 540, 110), fill='#ffd166')
        d.polygon([(0, 260), (180, 170), (360, 250), (520, 190), (W, 270), (W, H), (0, H)], fill='#588157')
        x = 40 + 70 * t
        d.rectangle((x, 270, x + 70, 300), fill='#d62828')              # a car driving right
        d.ellipse((x + 8, 292, x + 26, 310), fill='#222222')
        d.ellipse((x + 44, 292, x + 62, 310), fill='#222222')
    elif t < 17:
        im = Image.new('RGB', (W, H), '#14213d')
        d = ImageDraw.Draw(im)
        for i, top in enumerate((190, 130, 220, 100, 170, 140, 210, 120)):
            d.rectangle((i * 80 + 6, top, i * 80 + 72, H), fill='#33415c')
            for y in range(top + 14, H - 10, 28):
                d.rectangle((i * 80 + 18, y, i * 80 + 28, y + 10), fill='#8d99ae')
                d.rectangle((i * 80 + 48, y, i * 80 + 58, y + 10), fill='#8d99ae')
        if 11 <= t < 11.2:
            d.ellipse((440, 20, 560, 110), fill='#ffffff')
        if t >= 14:
            d.rectangle((60, 60, 240, 200), fill='#ffc300')
    elif t < 19:
        im = Image.new('RGB', (W, H), '#000000')
    else:
        im = Image.new('RGB', (W, H), '#f77f00')
        d = ImageDraw.Draw(im)
        d.ellipse((250, 130 + 8 * (t - 19), 390, 270 + 8 * (t - 19)), fill='#fcbf49')
        d.rectangle((0, 280, W, H), fill='#003049')
    return np.asarray(im)


def soundtrack():
    """kick and hi-hat at 120 bpm over four chords in A minor"""
    rng = np.random.default_rng(0)
    t = np.arange(SECONDS * SR) / SR
    x = np.zeros_like(t)
    chords = [(220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (196.0, 246.9, 293.7), (164.8, 196.0, 246.9)]
    for bar in range(SECONDS // 2):
        on = (t >= bar * 2) & (t < bar * 2 + 2)
        for note in chords[bar % 4]:
            x[on] += .08 * sum(np.sin(2 * np.pi * note * k * t[on]) / k for k in (1, 2, 3))
    for beat in np.arange(0, SECONDS, .5):
        i = int(beat * SR)
        n = np.arange(int(.18 * SR)) / SR
        x[i:i + len(n)] += .7 * np.sin(2 * np.pi * (50 * n + 4 * (1 - np.exp(-30 * n)))) * np.exp(-18 * n)
        j = i + int(.25 * SR)
        n = np.arange(int(.05 * SR)) / SR
        x[j:j + len(n)] += .25 * rng.standard_normal(len(n)) * np.exp(-90 * n)
    x[(t >= 17) & (t < 19)] = 0
    return (x / np.abs(x).max() * .8).astype(np.float32)


def make_video(path):
    with av.open(path, 'w') as out:
        video = out.add_stream('mpeg4', rate=FPS)
        video.width, video.height, video.pix_fmt, video.bit_rate = W, H, 'yuv420p', 3_000_000
        audio = out.add_stream('aac', rate=SR)
        audio.layout = 'mono'
        for i in range(SECONDS * FPS):
            out.mux(video.encode(av.VideoFrame.from_ndarray(picture(i / FPS), format='rgb24')))
        out.mux(video.encode())
        sound = soundtrack()
        for i in range(0, len(sound), 1024):
            frame = av.AudioFrame.from_ndarray(sound[None, i:i + 1024], format='fltp', layout='mono')
            frame.sample_rate = SR
            frame.pts = i
            out.mux(audio.encode(frame))
        out.mux(audio.encode())


def main():
    import clip
    import pack
    folder = os.path.join(HERE, 'demo')
    os.makedirs(folder, exist_ok=True)
    video = os.path.join(folder, 'video.mp4')
    make_video(video)
    print(f'watching {SECONDS} s of video at real speed...')
    clip.process(video, os.path.join(folder, 'clip'))
    pictures, tokens = pack.pack(os.path.join(folder, 'clip'), os.path.join(folder, 'pack'))
    print(f'\n{pictures} pictures, about {tokens} tokens. The notes:\n')
    with open(os.path.join(folder, 'pack', 'notes.txt'), encoding='utf-8') as f:
        print(f.read())
    print('What is really in the video:\n  ' + '\n  '.join(TRUTH))


if __name__ == '__main__':
    main()
