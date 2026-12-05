"""경로 판단(π_high) 출력 → 주행 제어(π_low) 입력 (5단계 B안, 2026-11-26 결정).

π_high: 0.25 s 간격 waypoint K개 (ego frame, 시간이 붙은 경로 = 속도 포함), 표본 S개.
π_low: 경로 모양(1 m 간격 10점, 자기가 Paths에서 뽑음) + 상한 속도 v_max 하나 (그 아래에서 스스로 속도를 고름).
    대표 경로 (choose_sample): 표본 사이 평균 거리로 가장 붐비는 표본(densest, 가까운 k개와의 평균 거리 최소) 중
        필요 기울기 변화 빠르기 ≤ max_lean_rate인 것. 그런 표본이 없으면 전체에서 가장 붐비는 표본.
    비용으로 고르기 (choose_sample_cost, 5-2b): 위 조건 + 지도 밖 점 비율 ≤ max_off + 이웃 등속 예측(predict_cv)과의
        처음 horizon 동안 최소 거리(clearance) ≥ safe_m인 표본 중 densest. 거리 조건을 만족하는 표본이 없으면 가장 먼 표본.
    모양 (to_paths): [지나온 궤적 trail_back_m (trail_points)] + [지금 접지점] + 합류 거리 밖의 대표 경로 점 → spline, ds 간격,
        끝은 직선 연장 (bicycle_il.rl.human_paths.polyline_paths). 지나온 궤적을 붙여 경로가 자전거 위치에서 방향·곡률이 이어지고,
        합류 거리(max(min_first_m, merge_time_s × v)) 안의 점을 버려 옆에 있는 경로로 급히 꺾지 않게 한다.
    속도 (near_speed): v_max 목표 = 가까운 horizon_s 동안 계획 경로의 평균 속도 (호 길이 / 시간).
    감소 속도 제한 (SlewLimiter): v_max가 내려갈 때 down_rate [m/s²] 이하로 (5-1: 큰 계단 감속에서 student가 넘어짐). 올라갈 때는 바로.
"""

from __future__ import annotations

import math

import numpy as np

from bicycle_il.rl.human_paths import polyline_paths

G = 9.81


def ego_to_world(pts: np.ndarray, p0: np.ndarray, psi: float) -> np.ndarray:
    """ego frame 점 (..., 2) → 월드. p = R(ψ) p_e + p0."""
    c, s = math.cos(psi), math.sin(psi)
    return np.stack([c * pts[..., 0] - s * pts[..., 1], s * pts[..., 0] + c * pts[..., 1]], axis=-1) + p0


def lean_rate_deg_s(paths_ego: np.ndarray, hz: float, window_s: float = 0.5) -> np.ndarray:
    """표본 경로 (S, K, 2) (원점에서 출발하는 ego frame) → 필요 기울기 φ_req = atan(v²κ/g)의 최대 변화 빠르기 (S,) [deg/s].

    점 속도·곡률은 원점을 앞에 붙인 점열의 중앙 차분 (4 Hz면 0.25 s 간격). window_s 간격의 차이로 잰다.
    """
    p = np.concatenate([np.zeros_like(paths_ego[:, :1]), paths_ego], axis=1)
    dt = 1.0 / hz
    d1 = np.gradient(p, dt, axis=1)
    d2 = np.gradient(d1, dt, axis=1)
    v = np.linalg.norm(d1, axis=-1)
    kap = (d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]) / np.maximum(v, 0.3) ** 3
    phi = np.degrees(np.arctan(v**2 * kap / G))
    lw = max(1, int(round(window_s * hz)))
    if phi.shape[1] <= lw:
        return np.zeros(len(phi))
    return np.abs(phi[:, lw:] - phi[:, :-lw]).max(axis=1) / (lw / hz)


def knn_spread(samples: np.ndarray, k: int) -> np.ndarray:
    """표본 (S, K, 2)마다 가까운 k개 표본과의 평균 경로 거리 (S,) (작을수록 붐빔, bicycle_il.planner.flow.densest와 같은 거리)."""
    d = np.linalg.norm(samples[:, None] - samples[None], axis=-1).mean(-1)  # (S, S)
    kk = min(k, len(samples) - 1)
    return np.sort(d, axis=1)[:, 1:kk + 1].mean(1)


def choose_sample(samples: np.ndarray, k: int, lean_rate: np.ndarray | None = None, max_lean_rate: float | None = None) -> int:
    """표본 (S, K, 2) 중 대표 하나의 번호. densest를 허용된 표본 안에서."""
    knn = knn_spread(samples, k)
    allowed = np.ones(len(samples), bool) if lean_rate is None or max_lean_rate is None else lean_rate <= max_lean_rate
    if not allowed.any():
        allowed[:] = True
    return int(np.flatnonzero(allowed)[np.argmin(knn[allowed])])


def predict_cv(nb_past: np.ndarray, nb_past_valid: np.ndarray, nb_mask: np.ndarray, hz: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """이웃 과거 (N, T_p, 2) (ego frame, 4 Hz) → 등속 예측 (N, k, 2) (지금 뒤 1/hz … k/hz s)와 쓸 수 있는 이웃 (N,).

    속도 = 마지막 두 표본 차이 × hz. 직전 표본이 없으면 정지로 본다. 지금 표본이 없는 이웃은 뺀다.
    """
    last, prev = nb_past[:, -1], nb_past[:, -2]
    ok = nb_mask & nb_past_valid[:, -1]
    vel = np.where(nb_past_valid[:, -2:-1], (last - prev) * hz, 0.0)
    tau = np.arange(1, k + 1) / hz
    return last[:, None] + vel[:, None] * tau[None, :, None], ok


def clearance(samples: np.ndarray, pred: np.ndarray, ok: np.ndarray, n_steps: int) -> np.ndarray:
    """표본 (S, K, 2)와 이웃 예측 (N, K, 2)의 같은 시각 거리 중 처음 n_steps 동안의 최솟값 (S,) [m]. 이웃이 없으면 inf."""
    if not ok.any():
        return np.full(len(samples), np.inf)
    d = np.linalg.norm(samples[:, None, :n_steps] - pred[None, ok, :n_steps], axis=-1)  # (S, N, n)
    return d.min(axis=(1, 2))


def choose_sample_cost(samples: np.ndarray, k: int, lean_rate: np.ndarray, max_lean_rate: float, clear: np.ndarray,
                       off_map: np.ndarray, safe_m: float, max_off: float) -> tuple[int, int]:
    """비용으로 고른 표본 번호와 경우 (0: 모든 조건을 만족하는 표본 중 densest, 1: 거리 조건을 만족하는 표본이 없어 가장 먼 표본).

    실행 가능(lean_rate ≤ max_lean_rate)·지도(off_map ≤ max_off) 조건은 만족하는 표본이 없으면 차례로 푼다.
    """
    knn = knn_spread(samples, k)
    base = lean_rate <= max_lean_rate
    if not base.any():
        base = np.ones(len(samples), bool)
    on_map = base & (off_map <= max_off)
    if not on_map.any():
        on_map = base
    ok = on_map & (clear >= safe_m)
    if ok.any():
        return int(np.flatnonzero(ok)[np.argmin(knn[ok])]), 0
    cand = np.flatnonzero(on_map)
    best = clear[cand].max()
    tie = cand[clear[cand] >= best - 1e-6]
    return int(tie[np.argmin(knn[tie])]), 1


def yielding_paths(samples: np.ndarray, hz: float, initial_speed: float, cap: float,
                   floor: float, deceleration: float) -> np.ndarray:
    """Retain each polyline but cap its forward travel by a gradually decreasing speed."""
    points = np.concatenate([np.zeros_like(samples[:, :1]), samples], axis=1)
    steps = np.linalg.norm(np.diff(points, axis=1), axis=-1)
    arc = np.pad(np.cumsum(steps, axis=1), ((0, 0), (1, 0)))
    # Midpoint speed on each 0.25 s interval, limited by the existing command slew.
    times = (np.arange(steps.shape[1]) + 0.5) / hz
    speeds = np.maximum(floor, max(initial_speed, cap) - deceleration * times)
    travel = np.cumsum(np.minimum(steps, speeds / hz), axis=1)
    result = np.empty_like(samples)
    for i, line in enumerate(points):
        for axis in range(2):
            result[i, :, axis] = np.interp(travel[i], arc[i], line[:, axis])
    return result


def near_speed(path_ego: np.ndarray, hz: float, horizon_s: float) -> float:
    """계획 경로 (K, 2) (원점 출발)의 처음 horizon_s 동안 평균 속도 [m/s]."""
    n = max(1, min(len(path_ego), int(round(horizon_s * hz))))
    p = np.concatenate([np.zeros((1, 2)), path_ego[:n]])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum() / (n / hz))


def to_paths(points_world: np.ndarray, ds: float, extend_m: float, min_length_m: float = 0.0):
    """월드 점 (P, 2) → (Paths, frame (3,) [x0, y0, ψ0], s_knots (P,) 각 점의 호 길이 [m]) 또는 None (움직인 점 2개 미만).

    Paths는 첫 점에서 +x로 출발하는 경로 좌표. 월드 = R(ψ0) q + (x0, y0).
    """
    res = polyline_paths(points_world, ds, extend_m, min_length_m=min_length_m)
    if res is None:
        return None
    paths, s_knots, frame = res
    return paths, frame, s_knots


def trail_points(trail: np.ndarray, back: list[float], heading: float) -> np.ndarray:
    """지나온 점 (n, 2) (시간 순, 마지막 = 지금)에서 지금부터 호 길이 back[i] [m] 뒤의 점들 (len(back), 2), 먼 것부터.

    궤적이 짧으면 가장 오래된 점에서 heading 반대로 곧게 늘인다.
    """
    pts = np.asarray(trail, dtype=np.float64)[::-1]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=-1) if len(pts) > 1 else np.zeros(0)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    hd = np.array([math.cos(heading), math.sin(heading)])
    out = []
    for b in sorted(back, reverse=True):
        if b <= s[-1]:
            out.append([np.interp(b, s, pts[:, 0]), np.interp(b, s, pts[:, 1])])
        else:
            out.append(pts[-1] - (b - s[-1]) * hd)
    return np.array(out)


def world_to_frame(p: np.ndarray, psi: float, frame: np.ndarray) -> tuple[np.ndarray, float]:
    """월드 위치·방향 → 경로 좌표 (frame = [x0, y0, ψ0])."""
    c, s = math.cos(frame[2]), math.sin(frame[2])
    d = np.asarray(p) - frame[:2]
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]]), psi - float(frame[2])


class SlewLimiter:
    """v_max 명령: 목표가 올라가면 바로, 내려가면 down_rate [m/s²] 이하로."""

    def __init__(self, value: float, down_rate: float | None):
        self.value, self.down_rate = float(value), down_rate

    def step(self, target: float, dt: float) -> float:
        if self.down_rate is None or target >= self.value:
            self.value = float(target)
        else:
            self.value = max(float(target), self.value - self.down_rate * dt)
        return self.value
