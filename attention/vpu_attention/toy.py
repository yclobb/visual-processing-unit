"""Toy world from the VPU doc ("First evidence: a toy simulation"), rebuilt from its description:
a 12x12 grid of pieces in 16 regions (3x3 pieces each), two moving event blobs plus isolated
events, and a noisy low-res hint per region. A look targets one piece and finds its event if it has
one. Score = event recall per frame (found / present), averaged over frames.

The doc's own toy code is not on this machine, so blob size, speed, event rates, noise and
episode length here are my guesses: compare ORDERINGS with the doc's table, not exact numbers.
"""
from __future__ import annotations

import numpy as np

from .searcher import AttentionSearcher, Config, Item

G, R = 12, 4                      # 12x12 pieces, 4x4 regions of 3x3


def make_items(hierarchy: bool = False) -> list[Item]:
    items = []
    if hierarchy:
        for rx in range(R):
            for ry in range(R):
                kids = [(x, y) for x in range(rx * 3, rx * 3 + 3) for y in range(ry * 3, ry * 3 + 3)]
                items.append(Item(("r", rx, ry), (rx * 3 + 1.0, ry * 3 + 1.0), None, 3.0, kids))
    for x in range(G):
        for y in range(G):
            parent = ("r", x // 3, y // 3) if hierarchy else None
            items.append(Item((x, y), (float(x), float(y)), parent, 1.0))
    return items


class World:
    def __init__(self, seed: int, frames: int = 10, blob_sigma: float = 1.3, blob_p: float = 0.85,
                 iso_p: float = 0.012, hint_noise: float = 0.15, speed: float = 0.7):
        self.rng = np.random.default_rng(seed)
        self.frames, self.sigma, self.blob_p, self.iso_p = frames, blob_sigma, blob_p, iso_p
        self.noise, self.t = hint_noise, 0
        self.c = self.rng.uniform(1, G - 2, size=(2, 2))
        ang = self.rng.uniform(0, 2 * np.pi, 2)
        self.v = speed * np.stack([np.cos(ang), np.sin(ang)], 1)
        xs, ys = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
        self.xy = np.stack([xs, ys], -1).astype(float)

    def step(self):
        """Advance one frame; returns (events GxG bool, region hint RxR)."""
        if self.t > 0:
            self.c += self.v
            for b in range(2):
                for a in range(2):
                    if not 0 <= self.c[b, a] <= G - 1:
                        self.v[b, a] *= -1
                        self.c[b, a] = np.clip(self.c[b, a], 0, G - 1)
        self.t += 1
        p = np.zeros((G, G))
        for b in range(2):
            d2 = ((self.xy - self.c[b]) ** 2).sum(-1)
            p = np.maximum(p, self.blob_p * np.exp(-d2 / (2 * self.sigma ** 2)))
        ev = (self.rng.random((G, G)) < p) | (self.rng.random((G, G)) < self.iso_p)
        frac = ev.reshape(R, 3, R, 3).mean((1, 3))
        hint = np.clip(frac + self.rng.normal(0, self.noise, (R, R)), 0, 1)
        return ev, hint


def piece_prior(hint: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(hint, 3, 0), 3, 1)


# ---------------- searchers under one interface: run_episode(policy, seed, B) -> mean recall ----
def run_searcher(cfg: Config, seed: int, B: int, frames: int = 10) -> float:
    w = World(seed, frames)
    items = make_items()
    s = AttentionSearcher(items, cfg)
    order = [it.id for it in items]
    rec = []
    for _ in range(frames):
        ev, hint = w.step()
        pr = piece_prior(hint)
        s.begin_frame(np.array([pr[x, y] for (x, y) in order]), B)
        found = 0
        for _ in range(B):
            a = s.next_look()
            if a is None:
                break
            r = 1.0 if ev[a] else 0.0
            found += r
            s.report(a, r)
        rec.append(found / ev.sum() if ev.sum() else 1.0)
    return float(np.mean(rec))


def run_greedy(seed: int, B: int, frames: int = 10) -> float:
    """Greedy priority queue: most promising piece first by the region hint (random tie-break)."""
    w = World(seed, frames)
    rng = np.random.default_rng(seed + 10_000)
    rec = []
    for _ in range(frames):
        ev, hint = w.step()
        pr = piece_prior(hint).ravel() + rng.random(G * G) * 1e-6
        pick = np.argsort(-pr)[:B]
        found = ev.ravel()[pick].sum()
        rec.append(found / ev.sum() if ev.sum() else 1.0)
    return float(np.mean(rec))


def run_random(seed: int, B: int, frames: int = 10) -> float:
    w = World(seed, frames)
    rng = np.random.default_rng(seed + 20_000)
    rec = []
    for _ in range(frames):
        ev, _ = w.step()
        pick = rng.choice(G * G, B, replace=False)
        rec.append(ev.ravel()[pick].sum() / ev.sum() if ev.sum() else 1.0)
    return float(np.mean(rec))
