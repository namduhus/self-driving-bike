"""경로 판단(π_high) 평가 지표: 예측 경로의 실행 가능성, 지도 밖 침범, 회피 장면 선택. numpy·torch.

경로: (B, K, 2) ego frame [m], 0.25 s 간격, 현재 위치(원점)는 포함하지 않는다.
지도 조각: (B, H, W) uint8, bicycle_il.data.maps의 ego crop 규약 (i: 앞쪽, j: 왼쪽).
"""

from __future__ import annotations

import numpy as np

G = 9.81


def path_kinematics(paths: np.ndarray, dt: float, span: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """원점에서 출발하는 경로 → 속도 (B, K + 1 − span) [m/s], 곡률 |κ| (B, K − span) [1/m]. 둘 다 span 구간 길이에서 잰다.

    속도 v_i = (s_{i+span} − s_i) / (span·dt) (s = 원점부터의 호 길이), 곡률 κ_i = |ψ_{i+span} − ψ_i| / (그 사이 호 길이).
    span = 1이면 0.25 s 구간마다라 생성 경로의 cm 흔들림도 속도·곡률 변화로 보인다. span = 4(1 s)면 1 s보다 짧은 변화
    (SDD 주석에서 믿기 어렵고, 하위 제어기가 구동 한계와 1 m 간격 재표본으로 걸러 내는 부분)를 뺀다.
    """
    p = np.concatenate([np.zeros_like(paths[:, :1]), paths], axis=1)
    seg = np.diff(p, axis=1)
    length = np.linalg.norm(seg, axis=-1)
    heading = np.unwrap(np.arctan2(seg[..., 1], seg[..., 0]), axis=1)
    arc = np.concatenate([np.zeros_like(length[:, :1]), np.cumsum(length, axis=1)], axis=1)  # (B, K + 1)
    speed = (arc[:, span:] - arc[:, :-span]) / (span * dt)
    between = arc[:, span + 1:] - arc[:, 1:-span]
    kappa = np.abs(heading[:, span:] - heading[:, :-span]) / np.maximum(between, 1e-3)
    return speed, kappa


def path_feasible(paths: np.ndarray, v_now: np.ndarray, dt: float, v_min: float, kappa_max: float,
                  phi_max_deg: float, moving_min: float = 0.3, span: int = 4) -> np.ndarray:
    """경로 전체가 v ≥ v_min, |κ| ≤ κ_max, 정상 선회 기울기 atan(v²|κ|/g) ≤ φ_max인가 → (B,) bool.

    속도·곡률은 span 구간(기본 4 = 1 s)에서 잰다(path_kinematics). 곡률은 속도가 moving_min보다 빠른 곳만 본다.
    학습 window 필터(1 s Savitzky–Golay)와 계산법이 달라 실제 경로에서도 100%가 되지는 않는다.
    """
    v, kap = path_kinematics(paths, dt, span)
    vk = v[:, 1:]  # 곡률 위치와 맞춘 속도 (B, K − span)
    kap = np.where(vk > moving_min, kap, 0.0)
    phi = np.degrees(np.arctan(np.max(vk**2 * kap, axis=1) / G))
    return (np.minimum(v.min(axis=1), v_now) >= v_min) & (kap.max(axis=1) <= kappa_max) & (phi <= phi_max_deg)


def off_map_fraction(paths: np.ndarray, crops: np.ndarray, front: float, back: float, side: float) -> np.ndarray:
    """예측 경로 점 중 지도 조각에서 주행 불가(0) 칸에 떨어진 비율 (B,). 조각 밖 점은 세지 않는다(모름)."""
    b, h, w = crops.shape
    i = np.floor((paths[..., 0] + back) / (front + back) * h).astype(np.int64)
    j = np.floor((paths[..., 1] + side) / (2 * side) * w).astype(np.int64)
    inside = (i >= 0) & (i < h) & (j >= 0) & (j < w)
    vals = np.ones(paths.shape[:2], dtype=bool)
    bi = np.broadcast_to(np.arange(b)[:, None], i.shape)
    vals[inside] = crops[bi[inside], i[inside], j[inside]] > 0
    bad = (~vals) & inside
    return bad.sum(axis=1) / np.maximum(inside.sum(axis=1), 1)


def avoidance_mask(d: dict, radius: float, half_angle_deg: float, min_lateral: float) -> np.ndarray:
    """회피 장면: 현재 진행 방향 ±half_angle, radius 안에 보행자가 있고 실제 미래에 옆으로 min_lateral 이상 비킨 window (B,)."""
    ped = d["nb_mask"] & (d["nb_class"] == 0)
    p = d["nb_past"][:, :, -1]
    dist = np.linalg.norm(p, axis=-1)
    ang = np.degrees(np.abs(np.arctan2(p[..., 1], p[..., 0])))
    ahead = (ped & (dist <= radius) & (ang <= half_angle_deg) & (p[..., 0] > 0)).any(axis=-1)
    return ahead & (np.abs(d["future"][..., 1]).max(axis=-1) >= min_lateral)


def pre_avoid_targets(d: dict, scenario_prefixes: tuple[str, ...], r_min: float, r_max: float, half_angle_deg: float,
                      clear_m: float) -> tuple[np.ndarray, np.ndarray]:
    """회피를 시작하기 전 window: 앞 r_min–r_max m, ±half_angle 안 보행자가 있고(가장 앞 번호 하나), 실제 경로가 그 보행자를
    clear_m보다 멀리 지나간 것. → (window 번호 (n,), 보행자 번호 (n,)). scenario_prefixes가 비면 시나리오로 거르지 않는다."""
    ped = d["nb_mask"] & (d["nb_class"] == 0)
    p = d["nb_past"][:, :, -1]
    dist = np.linalg.norm(p, axis=-1)
    ang = np.degrees(np.abs(np.arctan2(p[..., 1], p[..., 0])))
    cand = ped & (dist >= r_min) & (dist <= r_max) & (ang <= half_angle_deg) & (p[..., 0] > 0)
    ok = cand.any(-1)
    if scenario_prefixes and "scenario" in d:
        ok &= np.any([np.char.startswith(d["scenario"], s) for s in scenario_prefixes], axis=0)
    win = np.flatnonzero(ok)
    who = cand[win].argmax(-1)
    _, gap = pass_side(d["future"][win][:, None], d["nb_future"][win, who], d["nb_future_valid"][win, who])
    keep = gap[:, 0] > clear_m
    return win[keep], who[keep]


def pass_offset(paths: np.ndarray, ped_future: np.ndarray, ped_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """경로들이 보행자 옆을 얼마나 떨어져 지나가나. paths (B, S, K, 2), ped_future (B, K, 2), ped_valid (B, K).

    같은 시점 거리가 가장 작은 순간의 (경로 y − 보행자 y) [m] (+ = 보행자 왼쪽)와 그 거리 → (B, S), (B, S).
    """
    dd = np.linalg.norm(paths - ped_future[:, None], axis=-1)  # (B, S, K)
    dd = np.where(ped_valid[:, None], dd, np.inf)
    t = dd.argmin(-1)
    lat = np.take_along_axis(paths[..., 1], t[..., None], -1)[..., 0] - np.take_along_axis(
        np.broadcast_to(ped_future[:, None, :, 1], paths.shape[:-1]), t[..., None], -1)[..., 0]
    return lat, np.take_along_axis(dd, t[..., None], -1)[..., 0]


def pass_side(paths: np.ndarray, ped_future: np.ndarray, ped_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pass_offset의 부호(+ = 보행자 왼쪽)와 거리 → (B, S), (B, S)."""
    lat, gap = pass_offset(paths, ped_future, ped_valid)
    return np.sign(lat), gap


def side_masses(lat: np.ndarray, w: np.ndarray, center_m: float, clear_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """여러 경로의 옆 거리 lat (B, S)와 가중치 w (B, S, 합 1) → 가운데(|lat| < center_m)·왼쪽(lat ≥ clear_m)·오른쪽 질량 (B,) 3개.

    쌍봉(두 갈래)이면 왼쪽·오른쪽이 크고 가운데가 작다. 넓은 단봉이면 가운데가 크다.
    """
    return ((w * (np.abs(lat) < center_m)).sum(-1), (w * (lat >= clear_m)).sum(-1), (w * (lat <= -clear_m)).sum(-1))


def group_bootstrap_ci(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0,
                       level: float = 0.95) -> tuple[float, float, float]:
    """window별 값 (n,)의 평균과 group(녹화) 단위 bootstrap 신뢰구간 → (평균, 하한, 상한).

    같은 녹화의 window끼리는 상관이 있어 window를 독립으로 보면 구간이 너무 좁다. group을 복원 추출해 그 window를 모두 넣는다.
    """
    values = np.asarray(values, float)
    ug, inv = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(inv, weights=values, minlength=len(ug)), np.bincount(inv, minlength=len(ug))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ug), size=(n_boot, len(ug)))
    boot = sums[pick].sum(1) / counts[pick].sum(1)
    a = (1 - level) / 2
    return float(values.mean()), float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


def symmetric_targets(d: dict, r_min: float, r_max: float, lateral_max: float, goal_max_deg: float,
                      clear_m: float) -> tuple[np.ndarray, np.ndarray]:
    """대칭 장면: 보행자가 진로 바로 위(앞 r_min–r_max m, 옆 |y| ≤ lateral_max)에 있고 목표점이 거의 정면(±goal_max_deg)이며,
    실제 경로가 그 보행자를 clear_m보다 멀리 지나간 window → (window 번호, 보행자 번호). 어느 쪽으로 피할지를 입력이 덜 정한다."""
    ped = d["nb_mask"] & (d["nb_class"] == 0)
    p = d["nb_past"][:, :, -1]
    cand = ped & (p[..., 0] >= r_min) & (p[..., 0] <= r_max) & (np.abs(p[..., 1]) <= lateral_max)
    gang = np.degrees(np.abs(np.arctan2(d["goal"][:, 1], d["goal"][:, 0])))
    win = np.flatnonzero(cand.any(-1) & (gang <= goal_max_deg))
    who = cand[win].argmax(-1)
    _, gap = pass_side(d["future"][win][:, None], d["nb_future"][win, who], d["nb_future_valid"][win, who])
    keep = gap[:, 0] > clear_m
    return win[keep], who[keep]
