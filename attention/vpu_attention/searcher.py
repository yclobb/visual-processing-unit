"""VPU attention searcher: merged KR-UCT + SS-MCTS (docs/design.md, "Foveation").

A node of the search tree is an attention state (what has been looked at so far this frame);
an action is one look at a menu item (piece, region or swarm). The part-whole tree of pieces is
the MENU, not the search tree.

Selection rule (doc, verbatim formulas):
    k(i,j) = exp(-d(i,j)^2 / (2 l^2))
    N~_i   = N0 + sum_j k(i,j) N_j
    Q~_i   = (N0 V_prior,i + sum_j k(i,j) N_j Q_j) / (N~_i + eps)
    score  = Q~_i + C * pi_i * sqrt(ln N~_p / N~_i) + lam * |z_i| / sqrt(N~_i + 1)
    z_i    = N_i/(N_i+1) * (Q_i - mu_N(i)) / (sigma_N(i) + eps)     (0 below 3 looked neighbours)
    pi_i   = (b/B) * gamma^d  if use_depth_pressure else 1;  lam = 0 unless use_z_salience.

Choices the doc leaves open (mine, tunable, say so when reporting):
  * progressive widening ranks candidates by Q~ (the head-start-informed shared value);
  * statistics persist across frames but are multiplied by stat_decay at each new frame;
  * inside a plan, a simulated look counts as a virtual visit with its expected value Q~ (no
    rollouts); each tree edge backs up the mean expected reward per look of the rest of its plan.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Hashable, Iterable

import numpy as np


@dataclass
class Config:
    C: float = 0.3                 # exploration constant (doc: 0.3 from the toy)
    N0: float = 1.0                # head-start pseudo-visits (doc: 1)
    ell: float = 1.0               # kernel width, in parent-normalised distance units
    eps: float = 1e-9
    use_sharing: bool = True       # KR-UCT kernel sharing; False = each item sees only itself
    use_head_start: bool = True    # False = N0 0 (plain UCT: unvisited items are tried first)
    use_depth_pressure: bool = False  # gamma only acts with plan_depth > 1 (depth 0: gamma^0 = 1)
    gamma: float = 0.7
    use_z_salience: bool = False
    lam: float = 1.0               # salience weight, only used with use_z_salience
    z_split: float = 2.0           # |z| above this also opens an item's parts (with the flag)
    z_min_neighbours: int = 3
    neighbour_radius: float = 3.0  # kernel cut-off, in units of ell
    plan_depth: int = 1            # looks ahead per plan (doc: 2-3, redone after every look)
    sims_per_look: int = 16
    widen_c: float = 1.0           # k = ceil(widen_c * sqrt(node visits + 1))
    stat_decay: float = 0.5        # carried fraction of N and S per new frame
    expand_reward: float = 0.5     # a look rewarding at least this "surprised": open its parts


@dataclass
class Item:
    id: Hashable
    pos: tuple[float, float]
    parent: Hashable | None = None
    scale: float = 1.0             # size used to normalise distances among its children
    children: list = field(default_factory=list)


class _Node:
    __slots__ = ("visits", "n", "w", "kids")

    def __init__(self):
        self.visits = 0
        self.n: dict[int, float] = {}
        self.w: dict[int, float] = {}
        self.kids: dict[int, _Node] = {}


class AttentionSearcher:
    def __init__(self, items: Iterable[Item], config: Config | None = None, top_level: Iterable | None = None):
        self.cfg = config or Config()
        self.items: list[Item] = list(items)
        self.idx = {it.id: k for k, it in enumerate(self.items)}
        n = len(self.items)
        self.N = np.zeros(n)
        self.S = np.zeros(n)                       # sum of rewards, so N_j Q_j = S_j
        self.prior = np.zeros(n)
        tops = [it.id for it in self.items if it.parent is None] if top_level is None else list(top_level)
        self.on_menu = np.zeros(n, bool)
        self.on_menu[[self.idx[t] for t in tops]] = True
        self.relevance = np.ones(n)
        self.K = self._kernel()
        self._new_frame_state(budget=0)

    # ---- geometry -------------------------------------------------------------------------
    _K_CACHE: dict = {}

    def _kernel(self) -> np.ndarray:
        """K[i, j] = k(i, j) over N(i): i itself, siblings, and spatial neighbours. Cached per layout."""
        cfg, n = self.cfg, len(self.items)
        if not cfg.use_sharing:
            return np.eye(n)
        layout = tuple((it.pos, it.parent, self._parent_scale(it)) for it in self.items)
        key = (hash(layout), n, cfg.ell, cfg.neighbour_radius)
        hit = AttentionSearcher._K_CACHE.get(key)
        if hit is not None and hit[0] == layout:
            return hit[1]
        pos = np.array([it.pos for it in self.items], float)
        scale = np.array([self._parent_scale(it) for it in self.items])
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2) / scale[:, None]
        k = np.exp(-d ** 2 / (2 * cfg.ell ** 2))
        codes = {}
        pid = np.array([codes.setdefault(it.parent, len(codes)) for it in self.items])
        sib = pid[:, None] == pid[None, :]
        near = d <= cfg.neighbour_radius * cfg.ell
        K = np.where(sib | near, k, 0.0)
        np.fill_diagonal(K, 1.0)                   # k(i, i) = 1
        K.setflags(write=False)                    # shared between searchers: read-only
        if len(AttentionSearcher._K_CACHE) > 64:
            AttentionSearcher._K_CACHE.clear()
        AttentionSearcher._K_CACHE[key] = (layout, K)
        return K

    def _parent_scale(self, it: Item) -> float:
        if it.parent is None:
            return 1.0
        return max(self.items[self.idx[it.parent]].scale, 1e-9)

    # ---- frame loop -----------------------------------------------------------------------
    def _new_frame_state(self, budget: int):
        self.B = budget
        self.b = budget
        self.looked = np.zeros(len(self.items), bool)
        self.root = _Node()

    def begin_frame(self, priors: dict | np.ndarray, budget: int, relevance: dict | None = None):
        """priors: V_prior per item (periphery surprise + label entropy). Stats persist, decayed."""
        self.N *= self.cfg.stat_decay
        self.S *= self.cfg.stat_decay
        if isinstance(priors, dict):
            for k, v in priors.items():
                self.prior[self.idx[k]] = v
        else:
            self.prior[:] = priors
        if relevance:
            for k, v in relevance.items():
                self.relevance[self.idx[k]] = v
        self._new_frame_state(budget)

    def shift_stats(self, dx: float, dy: float, max_dist: float = 0.5):
        """Carry statistics along with the camera: content moved by (dx, dy) in item-position units.
        Each item takes the stats of the item that moved onto it (nearest within max_dist), else none.
        Call after begin_frame. Doc: camera motion is removed from every piece's own motion."""
        if dx == 0 and dy == 0:
            return
        pos = np.array([it.pos for it in self.items], float)
        moved = pos + np.array([dx, dy])
        d = np.linalg.norm(pos[:, None, :] - moved[None, :, :], axis=2)
        j = d.argmin(1)
        ok = d[np.arange(len(pos)), j] <= max_dist
        self.N = np.where(ok, self.N[j], 0.0)
        self.S = np.where(ok, self.S[j], 0.0)

    def focus(self, relevance: dict):
        """Task relevance from Claude's focus call; sticky until changed."""
        for k, v in relevance.items():
            self.relevance[self.idx[k]] = v

    # ---- statistics -----------------------------------------------------------------------
    def shared(self, extra_n: np.ndarray | None = None, extra_s: np.ndarray | None = None):
        """(N~, Q~) for every item. extra_* are virtual visits of a plan."""
        N0 = self.cfg.N0 if self.cfg.use_head_start else 0.0
        N, S = self.N, self.S
        if extra_n is not None:
            N, S = N + extra_n, S + extra_s
        Nt = N0 + self.K @ N
        Qt = (N0 * self.prior + self.K @ S) / (Nt + self.cfg.eps)
        if not self.cfg.use_head_start:
            Qt = np.where(Nt > 0, Qt, self.prior)   # unvisited: prior only orders ties
        return Nt, Qt

    def z(self, N: np.ndarray | None = None, S: np.ndarray | None = None) -> np.ndarray:
        """Neighbour variance (centre-surround contrast), shrunk by N_i/(N_i+1)."""
        cfg = self.cfg
        N = self.N if N is None else N
        S = self.S if S is None else S
        Q = np.where(N > 0, S / np.maximum(N, cfg.eps), 0.0)
        W = self.K.copy()
        np.fill_diagonal(W, 0.0)
        W = W * (N > 0)[None, :]                    # only neighbours that have been looked at
        cnt = (W > 0).sum(1)
        wsum = W.sum(1)
        mu = (W @ Q) / np.maximum(wsum, cfg.eps)
        var = (W @ (Q ** 2)) / np.maximum(wsum, cfg.eps) - mu ** 2
        sd = np.sqrt(np.maximum(var, 0.0))
        zz = N / (N + 1) * (Q - mu) / (sd + cfg.eps)
        return np.where(cnt >= cfg.z_min_neighbours, zz, 0.0)

    def scores(self, cand: np.ndarray, Nt, Qt, depth: int, z=None) -> np.ndarray:
        cfg = self.cfg
        Np = max(Nt[cand].sum(), math.e)
        pi = (self.b / max(self.B, 1)) * cfg.gamma ** depth if cfg.use_depth_pressure else 1.0
        s = Qt[cand] * self.relevance[cand] + cfg.C * pi * np.sqrt(math.log(Np) / np.maximum(Nt[cand], cfg.eps))
        if cfg.use_z_salience and z is not None:
            s = s + cfg.lam * np.abs(z[cand]) / np.sqrt(Nt[cand] + 1)
        return s

    # ---- planning -------------------------------------------------------------------------
    def _candidates(self, excluded: np.ndarray, Qt: np.ndarray, node_visits: int) -> np.ndarray:
        cand = np.flatnonzero(self.on_menu & ~excluded)
        if cand.size == 0:
            return cand
        k = math.ceil(self.cfg.widen_c * math.sqrt(node_visits + 1))
        if k < cand.size:                           # progressive widening by prior score
            cand = cand[np.argsort(-Qt[cand], kind="stable")[:k]]
        return cand

    def next_look(self):
        """Plan the next few looks and return the first one's item id (None if nothing left)."""
        cfg = self.cfg
        if self.b <= 0:
            return None
        if cfg.plan_depth <= 1:                     # one-step: the selection rule itself
            Nt, Qt = self.shared()
            zz = self.z() if cfg.use_z_salience else None
            cand = np.flatnonzero(self.on_menu & ~self.looked)
            if cand.size == 0:
                return None
            # no widening here: widening narrows a search node's children, and depth 1 has no tree
            s = self.scores(cand, Nt, Qt, 0, zz)
            return self.items[int(cand[int(np.argmax(s))])].id

        root = _Node()                              # replanned after every look
        for _ in range(cfg.sims_per_look):
            self._simulate(root)
        if not root.n:
            return None
        best = max(root.n, key=lambda a: (root.n[a], root.w[a] / root.n[a]))
        return self.items[best].id

    def _simulate(self, root: _Node):
        cfg = self.cfg
        n_items = len(self.items)
        extra_n = np.zeros(n_items)
        extra_s = np.zeros(n_items)
        excluded = self.looked.copy()
        path: list[tuple[_Node, int, float]] = []
        node = root
        for depth in range(cfg.plan_depth):
            # virtual visits of this node's own simulations join the shared statistics
            en, es = extra_n.copy(), extra_s.copy()
            for a, na in node.n.items():
                en[a] += na
                es[a] += node.w[a]
            Nt, Qt = self.shared(en, es)
            cand = self._candidates(excluded, Qt, node.visits)
            if cand.size == 0:
                break
            zz = self.z(self.N + en, self.S + es) if cfg.use_z_salience else None
            s = self.scores(cand, Nt, Qt, depth, zz)
            a = int(cand[int(np.argmax(s))])
            value = float(Qt[a] * self.relevance[a])   # leaf value: expected reward, no rollout
            path.append((node, a, value))
            excluded[a] = True
            extra_n[a] += 1
            extra_s[a] += value
            fresh = a not in node.n
            node = node.kids.setdefault(a, _Node())
            if fresh:
                break                                 # expand one new edge per simulation
        # back up: mean expected reward per look from each edge to the end of the plan
        for k, (nd, a, _) in enumerate(path):
            rest = [v for (_, _, v) in path[k:]]
            g = sum(rest) / len(rest)
            nd.visits += 1
            nd.n[a] = nd.n.get(a, 0) + 1
            nd.w[a] = nd.w.get(a, 0.0) + g

    # ---- feedback -------------------------------------------------------------------------
    def report(self, item_id, reward: float, uncertain: bool = False):
        """Result of a real look: reward = uncertainty drop x relevance - cost."""
        i = self.idx[item_id]
        self.N[i] += 1
        self.S[i] += reward
        self.looked[i] = True
        self.b -= 1
        surprised = reward >= self.cfg.expand_reward
        stands_out = self.cfg.use_z_salience and abs(self.z()[i]) > self.cfg.z_split
        if surprised or uncertain or stands_out:      # coarse to fine: its parts join the menu
            for c in self.items[i].children:
                self.on_menu[self.idx[c]] = True

    def menu(self) -> list:
        return [self.items[k].id for k in np.flatnonzero(self.on_menu)]
