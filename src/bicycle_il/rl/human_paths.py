"""사람 자전거 궤적(SDD window) → 무인 자전거가 따라갈 경로 (2차 실행 가능성 필터: 4b 학습 데이터를 3단계 student로 걸러 냄).

track 복원 (reconstruct_tracks)
    window마다 과거 T_p개(현재 포함)·미래 K개 표본이 ego frame으로 저장돼 있다 (bicycle_il.data.windows).
    월드로 되돌려 p = R(ψ0) p_e + p0 (pose = [x0, y0, ψ0]) 같은 (영상, track) 표본을 절대 격자 번호 m으로 모은다.
    과거 표본 j (0 … T_p − 1)의 m = m0 − T_p + 1 + j, 미래 표본 j (0 … K − 1)의 m = m0 + 1 + j.
경로 (polyline_paths)
    4 Hz 점(평활한 궤적에서 뽑은 것)을 호 길이(현의 길이 누적)로 매개한 cubic spline으로 잇고 ds 간격으로 다시 뽑는다.
        ψ = atan2(y′, x′),  κ = (x′y″ − y′x″) / (x′² + y′²)^{3/2}
    첫 점이 원점, 첫 방향이 +x가 되게 옮기고 돌린다 (bicycle_il.rl.path 규약: 경로는 원점에서 +x로 출발, 왼쪽 +y, κ > 0 = 왼쪽).
    마지막 점 뒤는 마지막 방향으로 곧게 늘인다 (정책이 앞 waypoint를 보므로).
    s_knots: 각 입력 점의 (실제) 호 길이 [m] = 사람이 t_k = k / hz에 있던 경로 위치 → 사람 속도 Δs / Δt.
    멈춰 있던 구간(점 간격 < 1 mm)은 spline에서 빼고, s_knots에서는 같은 값으로 둔다.
    매개가 현의 길이라 곡률은 점 사이에서 몇 % 출렁인다(1 m 간격, 반경 5 m에서 ±7%). 위치는 정확(cm 아래)하고 정책은 위치(waypoint)만 본다.
    곡률로 통계를 낼 때는 1 m 정도로 평균한다
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from bicycle_il.rl.path import Paths

_MIN_STEP = 1e-3  # [m]


def window_world_points(pose: np.ndarray, past: np.ndarray, future: np.ndarray, m0: int) -> tuple[np.ndarray, np.ndarray]:
    """window 하나의 표본을 월드로. pose (3,) [x0, y0, ψ0], past (T_p, 2), future (K, 2) ego [m] → (m (T_p + K,), xy (T_p + K, 2))."""
    tp, k = len(past), len(future)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    pe = np.concatenate([past, future]).astype(np.float64)
    xy = np.stack([c * pe[:, 0] - s * pe[:, 1], s * pe[:, 0] + c * pe[:, 1]], axis=-1) + pose[None, :2]
    m = np.concatenate([np.arange(m0 - tp + 1, m0 + 1), np.arange(m0 + 1, m0 + k + 1)])
    return m.astype(np.int64), xy


def reconstruct_tracks(pose: np.ndarray, past: np.ndarray, future: np.ndarray, m0: np.ndarray, video: np.ndarray,
                       track_id: np.ndarray) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """window 배열 (n, ...) → {(영상, track): (m (L,) 오름차순, xy (L, 2) 월드)}. 같은 m은 평균 (float32 반올림 차이뿐)."""
    acc: dict[tuple[int, int], dict[int, list]] = {}
    for i in range(len(m0)):
        m, xy = window_world_points(pose[i], past[i], future[i], int(m0[i]))
        d = acc.setdefault((int(video[i]), int(track_id[i])), {})
        for mj, pj in zip(m.tolist(), xy):
            d.setdefault(mj, []).append(pj)
    out = {}
    for key, d in acc.items():
        ms = np.array(sorted(d), dtype=np.int64)
        out[key] = (ms, np.stack([np.mean(d[m], axis=0) for m in ms.tolist()]))
    return out


def contiguous_from(ms: np.ndarray, xy: np.ndarray, m_start: int, max_len: int | None = None) -> np.ndarray:
    """m_start부터 격자 번호가 끊기지 않고 이어지는 점들 (L, 2). m_start가 없으면 빈 배열."""
    j = int(np.searchsorted(ms, m_start))
    if j >= len(ms) or ms[j] != m_start:
        return np.zeros((0, 2))
    gap = np.nonzero(np.diff(ms[j:]) != 1)[0]
    end = j + (int(gap[0]) + 1 if len(gap) else len(ms) - j)
    if max_len is not None:
        end = min(end, j + max_len)
    return xy[j:end]


def polyline_paths(xy: np.ndarray, ds: float, extend_m: float, min_length_m: float = 0.0,
                   dtype=torch.float64) -> tuple[Paths, np.ndarray, np.ndarray] | None:
    """점 (P, 2) [m] → (Paths (1 env, 원점 +x 출발), s_knots (P,) [m], frame (3,) [x0, y0, ψ0]). 움직인 점이 2개 미만이면 None.

    길이 = max(마지막 점 호 길이 + extend_m, min_length_m). frame: 경로 좌표 q → 입력 좌표 p = R(ψ0) q + (x0, y0).
    """
    xy = np.asarray(xy, dtype=np.float64)
    step = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    s_knots = np.concatenate([[0.0], np.cumsum(step)])
    keep = np.concatenate([[True], step >= _MIN_STEP])
    s_u, p_u = s_knots[keep], xy[keep]
    if len(s_u) < 2:
        return None
    if len(s_u) == 2:  # 직선 하나: spline 없이
        d = (p_u[1] - p_u[0]) / (s_u[1] - s_u[0])
        f = lambda s, nu=0: (p_u[0] + s[:, None] * d) if nu == 0 else (np.repeat(d[None], len(s), 0) if nu == 1  # noqa: E731
                                                                     else np.zeros((len(s), 2)))
    else:
        cs = CubicSpline(s_u, p_u)  # not-a-knot: 끝 접선이 natural보다 정확
        f = lambda s, nu=0: cs(s, nu)  # noqa: E731
    # 매개(현의 길이 누적) → 실제 호 길이: 0.01 매개 간격으로 적분 (원호 1 m 현이면 약 0.2% 차이)
    u_last = float(s_u[-1])
    u_fine = np.append(np.arange(0.0, u_last, 0.01), u_last)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(f(u_fine, 0), axis=0), axis=-1))])
    s_knots = np.interp(s_knots, u_fine, arc)
    s_last = float(arc[-1])
    length = max(s_last + extend_m, min_length_m)
    s = np.arange(0.0, length + 0.5 * ds, ds)
    inside = s <= s_last
    u = np.interp(s[inside], arc, u_fine)
    d1, d2 = f(u, 1), f(u, 2)
    psi_in = np.unwrap(np.arctan2(d1[:, 1], d1[:, 0]))
    sp = np.maximum(np.linalg.norm(d1, axis=-1), 1e-9)
    kap_in = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / sp**3
    p_in = f(u, 0)
    psi_end = float(psi_in[-1])
    out_s = s[~inside] - s_last
    p_end = f(np.array([u_last]), 0)[0]
    p_out = p_end[None] + out_s[:, None] * np.array([math.cos(psi_end), math.sin(psi_end)])[None]
    pts = np.concatenate([p_in, p_out])
    psi = np.concatenate([psi_in, np.full(len(out_s), psi_end)])
    kap = np.concatenate([kap_in, np.zeros(len(out_s))])
    psi0 = float(psi[0])  # 원점·+x로 옮기고 돌림
    c, sn = math.cos(psi0), math.sin(psi0)
    d = pts - pts[0]
    local = np.stack([c * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + c * d[:, 1]], axis=-1)
    t = lambda a: torch.as_tensor(a[None], dtype=dtype)  # noqa: E731
    return Paths(t(local), t(psi - psi0), t(kap), ds), s_knots, np.array([pts[0, 0], pts[0, 1], psi0])


def prepend_entry(paths: Paths, s_knots: np.ndarray, kappa0: float, straight_m: float, ramp_m: float) -> tuple[Paths, np.ndarray, float]:
    """경로 앞에 진입로를 붙인다: 직선 straight_m → 곡률을 0에서 kappa0까지 선형으로 바꾸는 ramp_m → 원래 경로.

    자전거는 똑바로 선 채 출발하므로, 사람이 이미 기울어 돌던 지점에서 바로 시작하면 따라 들어갈 수 없다. 진입로는 그 상태까지
    학습 경로처럼(직선과 곡선 사이 곡률 ramp) 들어가게 한다. 이어지는 점에서 위치·방향·곡률이 연속이다.
    → (새 경로 (원점 +x 출발), s_knots + 진입로 길이, 진입로 길이 [m])
    """
    from bicycle_il.rl.path import integrate

    ds = paths.ds
    n_s, n_r = int(round(straight_m / ds)), max(1, int(round(ramp_m / ds)))
    kap_e = np.concatenate([np.zeros(n_s), np.linspace(0.0, kappa0, n_r + 1)])
    entry = integrate(torch.as_tensor(kap_e[None], dtype=paths.xy.dtype), ds)
    xe, ye = (float(a) for a in entry.xy[0, -1])
    pe = float(entry.psi[0, -1])
    c, s = math.cos(pe), math.sin(pe)
    q = paths.xy[0]
    moved = torch.stack([xe + c * q[:, 0] - s * q[:, 1], ye + s * q[:, 0] + c * q[:, 1]], dim=-1)
    length = (len(kap_e) - 1) * ds
    xy = torch.cat([entry.xy[0, :-1], moved])[None]
    psi = torch.cat([entry.psi[0, :-1], paths.psi[0] + pe])[None]
    kap = torch.cat([entry.kappa[0, :-1], paths.kappa[0]])[None]
    return Paths(xy, psi, kap, ds), s_knots + length, length
