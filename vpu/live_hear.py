"""Live sound watcher: what is playing, as text lines. Sound is kept in memory for 30 s and never saved.

  python live_hear.py screen SECONDS OUTFILE   what the computer plays, only while an allowed window is in front (Windows)
  python live_hear.py FILE                     a video or audio file, fed in 1-s pieces as if live

Lines:  N bpm | key X | build / DROP / quiet / settles | ~ level mix hits/s | silence Ns | hit | audio starts"""
import os
import sys
import time

import numpy as np

import hear as H

STEP = 1.0                      # seconds of sound per feed

KEEP = 30                       # seconds of sound remembered (the key is measured on all of it)
WINDOW = 12                     # seconds the tempo, sections and levels are measured on
MIN_TEMPO = 6                   # seconds needed before tempo and bars mean anything
MIN_KEY = 15                    # seconds needed before a key means anything
CLEAR_BEAT = .25                # tempo autocorrelation above its background (30 clips: music >= .31, none .18-.31)
MUSIC_SHARE = .3                # a key line needs music in this share of the sound it was measured on

KIND = None                      # the sound classifier, used as a music gate for key lines; MUSICGATE=0 turns it off
if os.environ.get('MUSICGATE', '1') != '0':
    try:
        import sound_kind as KIND
        KIND.session()                                       # load the model now, not on the first sound
    except Exception as ex:
        KIND = None
        print(f'warning: sound classifier off ({type(ex).__name__}: {ex})', file=sys.stderr)


def db(power):
    return 10 * np.log10(power + 1e-12)


def ago(seconds, words):
    """a line that carries how long ago its sound happened; `when` turns that into a time"""
    return f'[-{seconds}] {words}'


def when(line, now):
    """'[-2] ~ loud' -> (now - 2, '~ loud')"""
    if line.startswith('[-'):
        seconds, words = line[2:].split('] ', 1)
        return now - float(seconds), words
    return now, line


class Ear:
    """Feed it sound a step at a time; each feed returns the lines that step produced.

    Sections are the same idea as hear.py's, decided as the bars come in, from the level of the lead+high bands:
    a rise over 2+ bars = build; a plateau after a build, or a 5 dB jump in bass+lead = drop;
    12 dB under the loud part = quiet."""

    def __init__(self):
        self.x = np.zeros(0, np.float32)    # the last KEEP seconds of sound
        self.t = 0.                         # time of the newest sound
        self.fed = 0                        # samples fed so far
        self.last = {}                      # name -> last value, for `steady`
        self.sounds = KIND and KIND.SoundTrack(H.SR)
        # first seconds
        self.low_level = self.high_level = None
        self.started = False
        # tempo and key
        self.bpm = None
        self.bpm_said = False
        self.beat = False                   # is there a clear beat right now?
        self.key = '?'
        # sections
        self.state = 'start'
        self.ref = -99                      # loudest bar so far, dB
        self.drop_bars = []                 # levels of the current drop's bars
        self.drop_level = -99               # their median: its usual level, not its first crash
        # levels
        self.top = -99                      # loudest 2 s so far, dB
        self.prev = None                    # total dB at the last level line
        self.prev_bands = None              # the same, per band
        self.silent_run = 0                 # frames of silence so far, carried across steps
        self.last_hit = -9

    def feed(self, samples, now):
        self.x = np.r_[self.x, samples][-int(KEEP * H.SR):]
        self.t = now
        self.fed += len(samples)
        if self.sounds:
            self.sounds.feed(samples)
        if len(self.x) < MIN_TEMPO * H.SR:
            return self._first_seconds()

        S, f = H.spec(self.x[-int(WINDOW * H.SR):])
        onsets = H.flux(S, f)
        E = H.band(S, f)
        return (self._tempo(onsets) + self._key() + self._section(E, onsets)
                + self._level(E, onsets) + self._silence(E) + self._hit(onsets))

    def _steady(self, name, value, same):
        """did this come out the same twice running? Only then is it worth saying."""
        before = self.last.get(name)
        self.last[name] = value
        return before is not None and same(before, value)

    def _first_seconds(self):
        """tempo and bars need 6 s; loudness does not: say when sound starts or stops"""
        if len(self.x) < H.SR:
            return []
        E = H.band(*H.spec(self.x[-H.SR:]))
        level = db(sum(E[b].mean() for b in H.BANDS))       # relative (+40 is normal here)
        self.low_level = level if self.low_level is None else min(self.low_level, level)
        self.high_level = level if self.high_level is None else max(self.high_level, level)
        if level - self.low_level >= 15 and not self.started:
            self.started = True
            return [ago(1, 'audio starts')]
        if level < self.high_level - 25:
            return [ago(1, '~ silent')]
        return []

    def _tempo(self, onsets):
        bpm = H.tempo(onsets)
        if self.bpm is None:
            self.bpm = bpm
        ac = H.autocorr(onsets - onsets.mean())
        lag = int(round(60 * H.FPS / bpm))
        background = np.median(ac[int(.3 * H.FPS):int(1 * H.FPS)])
        self.beat = ac[lag - 1:lag + 2].max() - background >= CLEAR_BEAT    # without one, tempo and sections are noise
        if not self.beat:
            return []
        # half, double, 2/3 and 3/2 are the same beat counted differently
        changed = all(abs(bpm / self.bpm - m) > .03 for m in (1, .5, 2, 2 / 3, 1.5))
        if changed and self._steady('bpm', bpm, lambda a, b: abs(a / b - 1) < .03) or not self.bpm_said:
            self.bpm = bpm
            self.bpm_said = True
            return [ago(f'{STEP:g}', f'{bpm:.0f} bpm')]
        return []

    def _key(self):
        """every 4 s; only over music, because any sound with pitch (speech, an engine) fits some key"""
        if len(self.x) <= MIN_KEY * H.SR or int(self.t) % 4 != 0:
            return []
        key, fit = H.key(*H.spec(self.x))
        if key != self.key and fit > .5 and self._steady('key', key, lambda a, b: a == b) and self._over_music():
            self.key = key
            return [ago(f'{STEP:g}', f'key {key}')]
        return []

    def _over_music(self):
        """was enough of the remembered sound music? (always yes with the gate off)"""
        if not self.sounds:
            return True
        end = self.fed / H.SR
        share = self.sounds.music_share(end - len(self.x) / H.SR, end)
        return share is not None and share >= MUSIC_SHARE

    def _section(self, E, onsets):
        bar = int(2 * 60 / self.bpm * H.FPS)                # frames in one "bar" (2 beats)
        levels = []                                         # per bar: (lead+high dB, bass dB)
        for i in range(len(onsets) // bar):
            span = slice(i * bar, (i + 1) * bar)
            levels.append((db(np.mean([E['lead'][span].mean(), E['high'][span].mean()])), db(E['bass'][span].mean())))
        if len(levels) < 3:
            return []
        if self.state != 'quiet':
            self.ref = max(self.ref, levels[-1][0])
        new = self._next_state(*levels[-3:])
        if self.state == 'drop':
            self.drop_bars = (self.drop_bars + [levels[-1][0]])[-16:]
            self.drop_level = float(np.median(self.drop_bars))
        else:
            self.drop_bars, self.drop_level = [], -99
        if new == self.state:
            return []
        self.state = new
        if not self.beat:
            return []
        words = {'build': 'build', 'drop': 'DROP', 'quiet': 'quiet', 'main': 'settles'}
        return [ago(f'{bar / H.FPS:.1f}', words[new])]      # stamped at the start of the bar that showed it

    def _next_state(self, bar0, bar1, bar2):
        """the section after the last three bars, each (lead+high dB, bass dB)"""
        (lead0, _), (lead1, bass1), (lead2, bass2) = bar0, bar1, bar2
        state = self.state
        if lead2 < self.ref - 12:
            return 'quiet'
        if state == 'drop':                                 # ends only when it clearly comes down; a wobble inside it is not a build
            return 'main' if len(self.drop_bars) >= 4 and lead2 < self.drop_level - 4 else 'drop'
        if lead2 - lead0 >= 1.5 and lead2 > lead1 > lead0:
            return 'build'
        if state == 'build' and lead2 - lead1 < .5:
            return 'drop'
        if state in ('quiet', 'start', 'main') and (lead2 + bass2) - (lead1 + bass1) >= 5:
            return 'drop'
        if state in ('build', 'quiet') and abs(lead2 - lead1) < 3:
            return state
        return 'main'

    def _level(self, E, onsets):
        """every 2 s, what those 2 s sounded like, so a gap in the log means nothing changed"""
        n = int(2 * H.FPS)
        bands = {b: db(E[b][-n:].mean()) for b in H.BANDS}
        total = db(sum(E[b][-n:].mean() for b in H.BANDS))
        self.top = max(self.top, total)
        if self.prev is None:
            self.prev = total
        if int(self.t) % 2 != 0:
            return []

        if total < self.top - 25 or total < 10:
            level = 'silent'
        elif total < self.top - 9:
            level = 'soft'
        elif total < self.top - 3:
            level = 'mid'
        else:
            level = 'loud'

        if bands['bass'] - bands['lead'] > 6:
            mix = 'bass'
        elif bands['lead'] - bands['bass'] > 6:
            mix = 'lead'
        else:
            mix = 'full'

        change = total - self.prev
        trend = ' up' if change > 2 else ' down' if change < -2 else ''

        o = onsets[-n:]
        peaks = (o[1:-1] > o[:-2]) & (o[1:-1] >= o[2:]) & (o[1:-1] > np.median(onsets) + 1.5 * onsets.std())
        hits = int(peaks.sum() / 2)

        moved = ''                                          # ONE band jumps on its own (hiss stops, bass enters)
        for b in ('bass', 'high'):
            step = bands[b] - (self.prev_bands or bands)[b]
            if abs(step) >= 12 and abs(step - change) >= 8:
                moved += f"; {b} {'up' if step > 0 else 'down'}"

        self.prev, self.prev_bands = total, bands
        return [ago(2, f'~ {level} {mix}{trend} {hits}/s{moved}')]

    def _silence(self, E):
        """near-total silences of 1 s or more: 50 dB under the loud part (dips between notes are 10-30)"""
        out = []
        n = int(STEP * H.FPS)
        quiet = db(sum(E[b][-n:] for b in H.BANDS)) < self.top - 50
        for j, is_quiet in enumerate(quiet):
            if is_quiet:
                self.silent_run += 1
                continue
            if self.silent_run >= 1.0 * H.FPS:
                out.append(ago(f'{(n - j + self.silent_run) / H.FPS:.1f}', f'silence {self.silent_run / H.FPS:.1f}s'))
            self.silent_run = 0
        return out

    def _hit(self, onsets):
        """one onset far above anything in the 5 s before it; at most one line per 3 s"""
        now = onsets[-int(STEP * H.FPS):]
        past = onsets[-int(6 * H.FPS):-int(STEP * H.FPS)]
        if len(past) and now.max() > 1.5 * past.max() and self.t - self.last_hit > 3:
            self.last_hit = self.t
            return [ago(f'{STEP:g}', 'hit')]
        return []


def resample(samples, sr):
    """speaker rate -> H.SR"""
    if sr % H.SR == 0:
        return samples[::sr // H.SR]
    return np.interp(np.arange(0, len(samples), sr / H.SR), np.arange(len(samples)), samples).astype(np.float32)


def file_lines(path, seconds=None):
    """[(time, words)] for a file, as if it had been heard live"""
    x = H.load(path)
    ear = Ear()
    step = int(STEP * H.SR)
    out = []
    for i in range(0, len(x), step):
        now = (i + step) / H.SR
        out += [when(line, now) for line in ear.feed(x[i:i + step], now)]
    return [(t, words) for t, words in out if seconds is None or round(t, 1) <= seconds]


def run_screen(seconds, outfile):
    import loopback
    from live_see import allowed_window
    ear = Ear()                                             # one Ear throughout: the same music often continues across a title change
    end = time.time() + seconds
    with open(outfile, 'w', encoding='utf-8', buffering=1) as log, loopback.Loop() as speakers:
        while time.time() < end:
            time.sleep(STEP)
            samples = speakers.read()
            if allowed_window() is None:
                continue                                    # not an allowed window: throw the sound away
            for line in ear.feed(resample(samples, speakers.sr), time.time()):
                t, words = when(line, time.time())
                log.write(time.strftime('%H:%M:%S ', time.localtime(t)) + words + '\n')


if __name__ == '__main__':
    if sys.argv[1] == 'screen':
        run_screen(float(sys.argv[2]), sys.argv[3])
    else:
        for t, words in file_lines(sys.argv[1]):
            print(f'{t:6.1f}  {words}')
