"""계층 통합(bicycle_il.hier): A* 전역 경로, 경로 판단 입력 window가 학습 window와 같음, 두 층 사이 변환."""

import math

import numpy as np
import pytest

from bicycle_il.data.maps import GridMap
from bicycle_il.data.sdd import Track, kinematics
from bicycle_il.data.windows import VideoIndex, WindowSpec, make_windows, sample_track
from bicycle_il.hier.interface import SlewLimiter, choose_sample, ego_to_world, lean_rate_deg_s, near_speed, to_paths, world_to_frame
from bicycle_il.hier.route import Route, astar, plan_route
from bicycle_il.hier.scene import agents_at, human_window


def test_astar_goes_around_wall_and_stays_free():
    free = np.ones((20, 20), bool)
    free[2:20, 10] = False  # 아래에서 막힌 벽, 위쪽 0–1행으로만 지나감
    cells = astar(free, (15, 2), (15, 17))
    assert cells is not None and cells[0] == (15, 2) and cells[-1] == (15, 17)
    assert all(free[r, c] for r, c in cells) and min(r for r, _ in cells) <= 1
    assert astar(np.zeros((5, 5), bool) | np.eye(5, dtype=bool), (0, 0), (4, 4)) is not None
    blocked = np.ones((5, 5), bool)
    blocked[:, 2] = False
    assert astar(blocked, (0, 0), (0, 4)) is None


def test_plan_route_on_grid_and_route_queries():
    g = np.zeros((40, 80), np.uint8)
    g[10:30, :] = 1  # 가로 띠 (y 2.5–7.5 m)
    gm = GridMap(g, 0.0, 0.0, 0.25)
    r = plan_route(gm, np.array([1.0, 5.0]), np.array([19.0, 5.0]), edge_weight=2.0, edge_d0=1.0)
    assert r is not None and 17.5 < r.length < 19.5
    assert (gm.lookup(r.xy) == 1).all()
    assert np.allclose(r.point_at(0.0), [1.0, 5.0]) and np.allclose(r.point_at(1e9), [19.0, 5.0])
    s = r.project(np.array([10.0, 5.3]))
    assert abs(s - 9.0) < 0.3
    rt = Route.from_points(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]))
    assert rt.project(np.array([10.2, 6.0]), s_prev=14.0) == pytest.approx(16.0, abs=1e-6)
    assert len(rt.slice_from(5.0, 4.0, 1.0)) == 5


def _track(tid, label, xy0, vel, f0, n):
    f = np.arange(f0, f0 + n)
    xy = np.asarray(xy0) + np.outer(np.arange(n) / 30.0, vel)
    return Track("s", "v", tid, label, f, xy, np.zeros(n, bool), np.zeros(n, bool))


def test_planner_window_matches_training_windows():
    """사람 track으로 만든 planner_window가 make_windows와 같은 과거·ego 상태·이웃 (같은 입력 규칙)."""
    spec = WindowSpec(hz=4.0, past=8, future=20, stride=4, goal_s=(5.0, 10.0), radius=10.0, n_neighbors=8, sector_r=5.0,
                      sector_deg=60.0, v_min=1.5, kappa_max=0.5, phi_max=math.radians(20))
    t_ego = _track(1, 1, [0.0, 0.0], [4.0, 0.3], 0, 600)
    others = [_track(10 + i, i % 3, [8.0 + 6 * i, -3.0 + i], [-0.5 + 0.2 * i, 1.0], 30 * i, 500) for i in range(6)]
    samples = []
    for t in [t_ego] + others:
        samples.append(sample_track(t, 30.0, 4.0, kinematics(t.xy, 30.0, 31, 3, 0.3)))
    index = VideoIndex(samples)
    ego = samples[0]
    wins = make_windows(ego, 0, index, spec, np.random.default_rng(0))
    assert len(wins) > 5
    for w in wins[::3]:
        i = int(w["m0"] - ego.m[0])
        got = human_window(ego, 0, index, i, ego.xy[i], spec)
        for key in ("past", "ego_state", "nb_past", "nb_past_valid", "nb_mask", "nb_class"):
            assert np.allclose(got[key], w[key], atol=1e-5), key


def test_agents_at_interpolates_and_excludes():
    a = _track(1, 0, [0.0, 0.0], [2.0, 0.0], 0, 300)
    b = _track(2, 1, [5.0, 5.0], [0.0, 1.0], 0, 300)
    idx = VideoIndex([sample_track(t, 30.0, 4.0, None) for t in (a, b)])
    xy, cls = agents_at(idx, 4.5, exclude_k=1)  # 격자 4와 5 사이 = 1.125 s
    assert len(xy) == 1 and cls[0] == 0 and np.allclose(xy[0], [2.25, 0.0], atol=1e-6)


def test_outer_pedestrian_history_uses_current_ring_and_past_observations():
    from bicycle_il.hier.interface import predict_cv
    from bicycle_il.hier.scene import outer_pedestrian_history

    # One new track at the outer boundary, one approaching from beyond it.
    tracks = [_track(1, 1, [0., 0.], [0., 0.], 0, 90),
              _track(2, 0, [20., 0.], [0., 0.], 30, 60),
              _track(3, 0, [22., 0.], [-3., 0.], 0, 90),
              _track(4, 0, [10., 0.], [0., 0.], 0, 90),
              _track(5, 1, [15., 0.], [0., 0.], 0, 90),
              _track(6, 0, [21., 0.], [0., 0.], 0, 90)]
    index = VideoIndex([sample_track(t, 30., 4., None) for t in tracks])
    past, valid = outer_pedestrian_history(index, 0, 4, np.zeros(2), 0., 10., 20.)
    assert valid.tolist() == [[False, True], [True, True]]
    predicted, ok = predict_cv(past, valid, valid[:, -1], 4., 4)
    assert ok.all()
    np.testing.assert_allclose(predicted[:, -1], [[20., 0.], [16., 0.]])


def test_interface_conversions():
    lim = SlewLimiter(6.0, 1.5)
    assert lim.step(2.0, 1.0) == 4.5 and lim.step(2.0, 1.0) == 3.0 and lim.step(5.0, 0.02) == 5.0
    assert SlewLimiter(6.0, None).step(2.0, 0.02) == 2.0
    straight = np.stack([np.arange(1, 21) * 1.0, np.zeros(20)], -1)  # 0.25 s마다 1 m = 4 m/s
    assert near_speed(straight, 4.0, 1.5) == pytest.approx(4.0)
    th = np.arange(1, 21) * 0.1  # 반경 5 m 원을 일정 속도로
    circle = np.stack([5 * np.sin(th), 5 * (1 - np.cos(th))], -1)
    zig = straight.copy()
    zig[:, 1] = 0.6 * np.sin(np.arange(20) * 1.2)
    lr = lean_rate_deg_s(np.stack([straight, circle, zig]), 4.0)
    assert lr[0] < 1e-6 and lr[2] > 45 and lr[1] < lr[2]
    S = np.stack([straight, straight + 0.01, straight + 0.02, zig])
    assert choose_sample(S, 2) in (0, 1, 2)
    assert choose_sample(S, 2, lean_rate=np.array([90.0, 90.0, 90.0, 10.0]), max_lean_rate=45.0) == 3
    p0, psi = np.array([3.0, -2.0]), 0.7
    w = ego_to_world(straight[:3], p0, psi)
    paths, frame, s_kn = to_paths(np.concatenate([p0[None], w]), 0.1, 5.0)
    q, dpsi = world_to_frame(p0, psi, frame)
    assert np.allclose(q, 0.0, atol=1e-9) and dpsi == pytest.approx(0.0, abs=1e-6)
    assert paths.xy.shape[1] > 30 and s_kn[0] == 0.0 and s_kn[-1] == pytest.approx(3.0, abs=0.01)


def test_trail_points_back_along_path_and_extends():
    from bicycle_il.hier.interface import trail_points

    trail = np.stack([np.linspace(0, 2, 21), np.zeros(21)], -1)  # +x로 2 m 지나옴, 지금 (2, 0)
    b = trail_points(trail, [1.5, 1.0, 0.5], 0.0)
    assert np.allclose(b, [[0.5, 0], [1.0, 0], [1.5, 0]])
    short = trail_points(trail[-3:], [1.5], math.pi / 2)  # 0.2 m뿐 → 가장 오래된 점 (1.8, 0)에서 −y로 1.3 m
    assert np.allclose(short, [[1.8, -1.3]])


def test_cost_selection_avoids_predicted_neighbor():
    from bicycle_il.hier.interface import choose_sample_cost, clearance, predict_cv

    # 이웃 하나가 오른쪽에서 왼쪽으로 지나감: 지금 (3, −1), 0.25 s 전 (3, −1.5) → 2 m/s로 +y
    nb_past = np.zeros((2, 8, 2))
    nb_past[0, -1], nb_past[0, -2] = [3.0, -1.0], [3.0, -1.5]
    valid = np.zeros((2, 8), bool)
    valid[0, -2:] = True
    pred, ok = predict_cv(nb_past, valid, np.array([True, False]), 4.0, 20)
    assert ok.tolist() == [True, False] and np.allclose(pred[0, 1], [3.0, 0.0])  # 0.5 s 뒤 (3, 0)
    t = np.arange(1, 21) / 4.0
    fast = np.stack([4.0 * t, np.zeros(20)], -1)  # 0.75 s에 x 3 m → 이웃과 만남
    slow = np.stack([1.5 * t, np.zeros(20)], -1)  # 이웃이 지나간 뒤 도착
    S = np.stack([fast, fast + 0.01, fast + 0.02, slow])
    clr = clearance(S, pred, ok, 12)
    assert clr[0] < 1.0 and clr[3] > 1.0
    i, case = choose_sample_cost(S, 2, np.zeros(4), 45.0, clr, np.zeros(4), 1.0, 0.1)
    assert i == 3 and case == 0  # 붐비는 쪽(빠른 표본)이 아니라 안전한 느린 표본
    i2, case2 = choose_sample_cost(S[:3], 2, np.zeros(3), 45.0, clr[:3], np.zeros(3), 1.0, 0.1)
    assert case2 == 1 and i2 == int(np.argmax(clr[:3]))  # 안전한 표본이 없으면 가장 먼 것
    i3, _ = choose_sample_cost(S, 2, np.zeros(4), 45.0, clr, np.array([0, 0, 0, 0.5]), 1.0, 0.1)
    assert i3 != 3  # 지도 밖 표본은 거리보다 먼저 거름


def test_yield_candidate_retimes_a_crossing_and_respects_other_traffic():
    from bicycle_il.hier.loop import HierController, LoopConfig

    # Two-second crossing at x=8: the pedestrian and the original 4 m/s bike coincide.
    hz = 4
    t = np.arange(1, 21) / hz
    path = np.stack([4*t, np.zeros_like(t)], axis=-1)[None]
    pedestrian = np.stack([np.full_like(t, 8.), 2*(t-2)], axis=-1)
    cfg = LoopConfig(yield_trigger_m=1.5)
    ctrl = object.__new__(HierController)
    ctrl.cfg = cfg
    ctrl.limiter = SlewLimiter(4., cfg.down_slew_m_s2)
    ctrl._crop = np.ones((96,96))
    ctrl.crop_cfg = dict(front_m=16., back_m=8., side_m=12.)
    mask = np.array([True])
    slower, gap = ctrl.yield_candidate(path, 4., pedestrian[None], mask, mask, 0., 0., 12)
    assert gap >= 1 and slower[7,0] < 8
    assert np.all(np.diff(slower[:,0]) > 0) and np.all(slower[:,1] == 0)
    # A vehicle directly on the retimed path violates the baseline's retained 1 m clearance.
    pred = np.stack([pedestrian, slower])
    assert ctrl.yield_candidate(path, 4., pred, np.array([True, True]), np.array([True, False]),
                                0.9, 0.9, 12) is None


def test_goal_approach_filters_direct_path_and_short_candidates():
    from bicycle_il.hier.loop import HierController, LoopConfig

    ctrl = object.__new__(HierController)
    ctrl.cfg = LoopConfig(approach_detour=True)
    ctrl.limiter = SlewLimiter(1.5, ctrl.cfg.down_slew_m_s2)
    ctrl._crop = np.ones((96, 96))
    ctrl.crop_cfg = dict(front_m=16., back_m=8., side_m=12.)
    ctrl._win = dict(goal=np.array([8., 0.]), nb_mask=np.array([True]), nb_class=np.array([0]),
                     nb_past_valid=np.ones((1, 8), bool),
                     nb_past=np.broadcast_to([3., 0.], (1, 8, 2)))
    x = np.arange(1, 21)*0.5
    direct = np.column_stack([x, np.zeros_like(x)])
    too_short = direct * 0.1
    detour = np.column_stack([x, x * 0.6])
    assert ctrl.choose_approach(np.stack([direct, too_short]), 1.5) is None
    diagnostics = {}
    chosen = ctrl.choose_approach(np.stack([direct, too_short, detour]), 1.5, diagnostics)
    assert diagnostics["failed"]["length"] == [1]
    assert diagnostics["failed"]["pedestrian"] == diagnostics["failed"]["clearance"] == [0]
    assert diagnostics["failed"]["other_agent"] == []
    assert diagnostics["eligible"] == [2] and diagnostics["chosen"] == 2
    assert chosen is not None and np.allclose(chosen[:,1], 0.6 * chosen[:,0])
    assert np.linalg.norm(chosen[11]) == pytest.approx(4.5)


def test_goal_approach_only_requests_candidates_for_a_predicted_encounter(monkeypatch):
    from types import SimpleNamespace
    from bicycle_il.hier import loop

    pos = np.zeros(2)
    ep = SimpleNamespace(m0=7, human_past=np.zeros((8, 2)), owner_xy=np.array([8., 0.]), k_ego=0)
    route = SimpleNamespace(length=8., project=lambda p, prev: 0.)
    cfg = loop.LoopConfig(approach_detour=True)
    ctrl = loop.HierController(ep, None, None, route, SimpleNamespace(past=8), cfg,
                               "flow", planner=SimpleNamespace(use_map=False), v0=1.5)
    ped_history = np.zeros((1, 8, 2))
    def observation(*args):
        return dict(goal=ep.owner_xy, nb_past=ped_history, nb_past_valid=np.ones((1, 8), bool),
                    nb_class=np.array([0]), nb_mask=np.array([True]))
    monkeypatch.setattr(loop, "planner_window", observation)
    ped_history[:] = [3., 2.]
    assert ctrl.begin_replan(0., pos, 0., pos, 1.5) is None
    ped_history[:] = [3., 0.]
    assert ctrl.begin_replan(0., pos, 0., pos, 1.5) is not None
