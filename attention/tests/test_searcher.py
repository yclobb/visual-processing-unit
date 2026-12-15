import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vpu_attention.searcher import AttentionSearcher, Config, Item  # noqa: E402


def line(n=3, **kw):
    items = [Item(i, (float(i), 0.0)) for i in range(n)]
    return AttentionSearcher(items, Config(**kw))


def test_kernel_matches_doc_formula():
    s = line(3, ell=1.0)
    assert s.K[0, 0] == 1.0
    assert math.isclose(s.K[0, 1], math.exp(-1 / 2))
    assert math.isclose(s.K[0, 2], math.exp(-4 / 2))


def test_shared_stats_hand_computed():
    s = line(2, ell=1.0, N0=1.0)
    s.begin_frame(np.array([0.2, 0.4]), budget=4)
    s.N[:] = [2, 0]
    s.S[:] = [2 * 0.9, 0]
    Nt, Qt = s.shared()
    k = math.exp(-0.5)
    assert math.isclose(Nt[1], 1 + k * 2)
    assert math.isclose(Qt[1], (1 * 0.4 + k * 1.8) / (1 + 2 * k), rel_tol=1e-6)
    assert math.isclose(Nt[0], 1 + 2)
    assert math.isclose(Qt[0], (0.2 + 1.8) / 3, rel_tol=1e-6)


def test_no_echo_shared_values_not_reshared():
    # item 2 borrows only from looks actually made (N_j, S_j); item 1 has none, so adds nothing
    s = line(3, ell=1.0)
    s.begin_frame(np.zeros(3), 4)
    s.N[:] = [1, 0, 0]
    s.S[:] = [1, 0, 0]
    Nt, Qt = s.shared()
    assert math.isclose(Nt[2], 1 + math.exp(-2) * 1)


def test_sharing_off_is_identity():
    s = line(3, use_sharing=False)
    assert np.allclose(s.K, np.eye(3))


def test_score_formula():
    s = line(2, C=0.3)
    s.begin_frame(np.array([0.5, 0.1]), 4)
    Nt, Qt = s.shared()
    cand = np.array([0, 1])
    sc = s.scores(cand, Nt, Qt, 0)
    Np = max(Nt.sum(), math.e)
    want = Qt + 0.3 * np.sqrt(math.log(Np) / Nt)
    assert np.allclose(sc, want)


def test_depth_pressure_scales_exploration():
    s = line(2, use_depth_pressure=True, gamma=0.5, C=1.0)
    s.begin_frame(np.zeros(2), 4)
    s.b = 2
    Nt, Qt = s.shared()
    cand = np.array([0, 1])
    e0 = s.scores(cand, Nt, Qt, 0) - Qt
    e1 = s.scores(cand, Nt, Qt, 1) - Qt
    assert np.allclose(e1, e0 * 0.5)
    s2 = line(2, C=1.0)
    s2.begin_frame(np.zeros(2), 4)
    Nt2, Qt2 = s2.shared()
    assert np.allclose(e0, (s2.scores(cand, Nt2, Qt2, 0) - Qt2) * 0.5)  # b/B = 2/4


def test_z_zero_below_three_looked_neighbours_and_shrunk():
    items = [Item(i, (float(i), 0.0)) for i in range(5)]
    s = AttentionSearcher(items, Config(ell=10.0))
    s.N[:] = [1, 1, 1, 0, 0]
    s.S[:] = [1, 0, 0, 0, 0]
    assert s.z()[0] == 0.0             # only 2 looked neighbours
    s.N[:] = [1, 1, 1, 1, 0]
    s.S[:] = [1, 0, 0.2, 0, 0]
    z = s.z()
    assert z[0] > 0 and z[1] < 0
    W = s.K[0, 1:4]
    Q = np.array([0, 0.2, 0])
    mu = (W * Q).sum() / W.sum()
    sd = math.sqrt((W * Q ** 2).sum() / W.sum() - mu ** 2)
    assert math.isclose(z[0], 0.5 * (1 - mu) / (sd + 1e-9), rel_tol=1e-6)


def test_coarse_to_fine_menu():
    items = [Item("r", (0, 0), None, 2.0, ["a", "b"]), Item("a", (0, 0), "r"), Item("b", (1, 0), "r")]
    s = AttentionSearcher(items, Config())
    s.begin_frame({"r": 0.5, "a": 0, "b": 0}, 3)
    assert s.menu() == ["r"]
    assert s.next_look() == "r"
    s.report("r", 0.1)                 # not surprising, not uncertain: parts stay closed
    assert s.menu() == ["r"]
    s.report("r", 0.9)                 # surprising: parts join
    assert set(s.menu()) == {"r", "a", "b"}


def test_no_repeat_look_in_frame_and_budget():
    s = line(3)
    s.begin_frame(np.array([0.9, 0.1, 0.1]), 2)
    a = s.next_look(); s.report(a, 0)
    b = s.next_look(); s.report(b, 0)
    assert a != b
    assert s.next_look() is None       # budget spent


def test_hit_pulls_next_look_to_its_neighbour():
    # KR-UCT's point: an event at 5 raises its neighbour 6 above an equal-prior far piece 0
    items = [Item(i, (float(i), 0.0)) for i in range(12)]
    s = AttentionSearcher(items, Config(ell=1.0, C=0.05))
    s.begin_frame(np.full(12, 0.1), 3)
    s.report(5, 1.0)
    assert s.next_look() in (4, 6)


def test_planner_depth_runs_and_respects_menu():
    s = line(6, plan_depth=3, sims_per_look=24)
    s.begin_frame(np.linspace(0, 1, 6), 3)
    seen = []
    for _ in range(3):
        a = s.next_look(); seen.append(a); s.report(a, 0.0)
    assert len(set(seen)) == 3
    assert s.next_look() is None


def test_persistence_decay():
    s = line(2, stat_decay=0.5)
    s.begin_frame(np.zeros(2), 2)
    s.report(0, 1.0)
    s.begin_frame(np.zeros(2), 2)
    assert s.N[0] == 0.5 and s.S[0] == 0.5


def test_shift_stats_follows_camera():
    items = [Item((x, y), (float(x), float(y))) for y in range(2) for x in range(3)]
    s = AttentionSearcher(items, Config())
    s.N[s.idx[(0, 0)]] = 2
    s.S[s.idx[(0, 0)]] = 1
    s.shift_stats(1.0, 0.0)                    # content moved one cell right
    assert s.N[s.idx[(1, 0)]] == 2 and s.S[s.idx[(1, 0)]] == 1
    assert s.N[s.idx[(0, 0)]] == 0             # nothing moved onto the left column
    s.shift_stats(-1.4, 0.0)                   # 1.4 cells left: nearest is 0.4 away -> carried
    assert s.N[s.idx[(0, 0)]] == 2
