"""SDD 자전거 학습 window: 4 Hz 재표본, ego frame, 주변 agent, hindsight goal, 1차 실행 가능성, 상호작용 표시 (4a·4b).

시간 격자: 모든 track을 같은 절대 격자 t = m / hz (m 정수)에서 다시 뽑는다. 프레임으로는 m·fps/hz (30 fps, 4 Hz면 7.5 프레임 간격)이고,
    평활한 위치·속도·곡률을 프레임 사이에서 선형 보간한다. 같은 m이면 같은 순간이라 주변 agent를 바로 맞출 수 있다.
window (현재 표본 i, 절대 격자 m0)
    past  (T_p, 2): 표본 i − T_p + 1 … i (현재 포함), future (K, 2): i + 1 … i + K. ego frame [m]
    ego frame: 현재 위치가 원점, 진행 방향(평활 속도의 방향)이 +x, 왼쪽이 +y. p_e = R(−ψ)(p − p_now)
    goal (2,): t + T_g의 실제 위치 (T_g ~ U[goal_s], track 끝을 넘으면 track 끝. future 끝보다 멀다)
    ego_state (3,): [속도 m/s, yaw rate ψ̇ = vκ rad/s, 곡률 κ 1/m] (정지해 κ가 없으면 0)
    neighbors: 현재 반경 radius 안의 다른 agent 중 가까운 N개. 과거·미래 위치 (ego frame)와 시점별 유효 표시, 클래스
    feasible: 현재~미래 표본이 모두 v ≥ v_min, |κ| ≤ κ_max, φ_req ≤ φ_max
    interaction: 현재 전방 부채꼴(sector_r, ±sector_deg) 안에 보행자가 있는가
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bicycle_il.data.sdd import G, Kinematics, Track


@dataclass
class Sampled:
    """track 하나를 절대 4 Hz 격자에서 뽑은 것. 배열 길이 L."""

    track: Track
    m: np.ndarray  # (L,) int64 절대 격자 번호 (연속)
    xy: np.ndarray  # (L, 2) [m]
    speed: np.ndarray  # (L,) [m/s] (평활 없으면 nan)
    kappa: np.ndarray  # (L,) [1/m] (정의 안 되면 nan)
    heading: np.ndarray  # (L,) [rad] (평활 없으면 nan)


def sample_track(track: Track, fps: float, hz: float, kin: Kinematics | None) -> Sampled | None:
    """track → 절대 격자 표본. kin이 있으면 평활 값을, 없으면(짧은 track) 원래 위치만 쓴다. 표본이 없으면 None."""
    f0, f1 = float(track.frame[0]), float(track.frame[-1])
    m = np.arange(math.ceil(f0 * hz / fps), math.floor(f1 * hz / fps) + 1, dtype=np.int64)
    if len(m) == 0:
        return None
    f = m * fps / hz
    src = kin.xy if kin is not None else track.xy
    xy = np.stack([np.interp(f, track.frame, src[:, 0]), np.interp(f, track.frame, src[:, 1])], axis=-1)
    nan = np.full(len(m), np.nan)
    if kin is None:
        return Sampled(track, m, xy, nan, nan, nan.copy())
    heading = np.interp(f, track.frame, np.unwrap(kin.heading))
    kappa = np.interp(f, track.frame, np.nan_to_num(kin.kappa, nan=np.inf))  # nan 구간을 inf로 넘겨 표시
    kappa[~np.isfinite(kappa)] = np.nan
    return Sampled(track, m, xy, np.interp(f, track.frame, kin.speed), kappa, heading)


def to_ego(xy: np.ndarray, origin: np.ndarray, heading: float) -> np.ndarray:
    """월드 (..., 2) → ego frame. p_e = R(−ψ)(p − origin)."""
    c, s = math.cos(heading), math.sin(heading)
    d = xy - origin
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)


@dataclass(frozen=True)
class WindowSpec:
    hz: float
    past: int  # T_p
    future: int  # K
    stride: int  # 표본 단위
    goal_s: tuple[float, float]
    radius: float  # 주변 agent 반경 [m]
    n_neighbors: int
    sector_r: float  # 상호작용 부채꼴 반경 [m]
    sector_deg: float  # 부채꼴 반각 [deg]
    v_min: float
    kappa_max: float
    phi_max: float  # [rad]

    @classmethod
    def from_config(cls, w: dict, f: dict) -> "WindowSpec":
        return cls(hz=w["hz"], past=w["past"], future=w["future"], stride=w["stride"], goal_s=tuple(w["goal_s"]),
                   radius=w["neighbor_radius_m"], n_neighbors=w["n_neighbors"], sector_r=w["sector_radius_m"],
                   sector_deg=w["sector_half_angle_deg"], v_min=f["v_min_m_s"], kappa_max=f["kappa_max_per_m"],
                   phi_max=math.radians(f["phi_max_deg"]))


class VideoIndex:
    """영상 하나의 모든 표본. at(m0) → 그 순간 있는 (표본 번호, 위치)."""

    def __init__(self, samples: list[Sampled]):
        self.samples = samples
        self._m = np.concatenate([s.m for s in samples]) if samples else np.zeros(0, np.int64)
        self._k = np.concatenate([np.full(len(s.m), k) for k, s in enumerate(samples)]) if samples else self._m
        self._xy = np.concatenate([s.xy for s in samples]) if samples else np.zeros((0, 2))
        order = np.argsort(self._m, kind="stable")
        self._m, self._k, self._xy = self._m[order], self._k[order], self._xy[order]

    def at(self, m0: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = np.searchsorted(self._m, [m0, m0 + 1])
        return self._k[lo:hi], self._xy[lo:hi]

    def positions(self, k: int, ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """표본 k의 격자 번호 ms에서의 위치 (len, 2)와 유효 (len,)."""
        s = self.samples[k]
        j = ms - s.m[0]
        ok = (j >= 0) & (j < len(s.m))
        out = np.zeros((len(ms), 2))
        out[ok] = s.xy[j[ok]]
        return out, ok


def make_windows(ego: Sampled, k_ego: int, index: VideoIndex, spec: WindowSpec, rng: np.random.Generator) -> list[dict]:
    """자전거 표본 하나에서 window들 (stride 간격). ego는 index.samples[k_ego]여야 한다."""
    L, out = len(ego.m), []
    n, tp, kf = spec.n_neighbors, spec.past, spec.future
    for i in range(tp - 1, L - kf, spec.stride):
        m0, p0, psi = int(ego.m[i]), ego.xy[i], float(ego.heading[i])
        if not np.isfinite(psi):
            continue
        seg = slice(i, i + kf + 1)
        v, kap = ego.speed[seg], ego.kappa[seg]
        with np.errstate(invalid="ignore"):
            phi = np.arctan(v**2 * np.abs(kap) / G)
            feasible = bool(np.all(v >= spec.v_min) and np.all(np.abs(kap) <= spec.kappa_max) and np.all(phi <= spec.phi_max))
        g = min(i + int(round(rng.uniform(*spec.goal_s) * spec.hz)), L - 1)
        ks, xys = index.at(m0)
        others = ks != k_ego
        ks, xys = ks[others], xys[others]
        rel = to_ego(xys, p0, psi)
        dist = np.linalg.norm(rel, axis=-1)
        cls = np.array([index.samples[k].track.label for k in ks], dtype=np.int64)
        ang = np.degrees(np.abs(np.arctan2(rel[:, 1], rel[:, 0])))
        interaction = bool(np.any((cls == 0) & (dist <= spec.sector_r) & (ang <= spec.sector_deg)))
        near = np.argsort(dist)[: n]
        near = near[dist[near] <= spec.radius]
        nb_past, nb_pv = np.zeros((n, tp, 2), np.float32), np.zeros((n, tp), bool)
        nb_fut, nb_fv = np.zeros((n, kf, 2), np.float32), np.zeros((n, kf), bool)
        nb_cls, nb_mask = np.zeros(n, np.int64), np.zeros(n, bool)
        ms_p, ms_f = np.arange(m0 - tp + 1, m0 + 1), np.arange(m0 + 1, m0 + kf + 1)
        for a, j in enumerate(near):
            kk = int(ks[j])
            pp, ok_p = index.positions(kk, ms_p)
            pf, ok_f = index.positions(kk, ms_f)
            nb_past[a], nb_pv[a] = np.where(ok_p[:, None], to_ego(pp, p0, psi), 0.0), ok_p
            nb_fut[a], nb_fv[a] = np.where(ok_f[:, None], to_ego(pf, p0, psi), 0.0), ok_f
            nb_cls[a], nb_mask[a] = cls[j], True
        future = to_ego(ego.xy[i + 1:i + kf + 1], p0, psi)
        ped = nb_mask & (nb_cls == 0)
        d_ped = np.linalg.norm(nb_fut[ped] - future[None], axis=-1)[nb_fv[ped]] if ped.any() else np.zeros(0)
        out.append({
            "past": to_ego(ego.xy[i - tp + 1:i + 1], p0, psi).astype(np.float32),
            "future": future.astype(np.float32),
            "goal": to_ego(ego.xy[g], p0, psi).astype(np.float32),
            "ego_state": np.array([ego.speed[i], ego.speed[i] * np.nan_to_num(ego.kappa[i]), np.nan_to_num(ego.kappa[i])],
                                  np.float32),
            "nb_past": nb_past, "nb_past_valid": nb_pv, "nb_future": nb_fut, "nb_future_valid": nb_fv,
            "nb_class": nb_cls, "nb_mask": nb_mask,
            "pose": np.array([p0[0], p0[1], psi]), "m0": m0, "feasible": feasible, "interaction": interaction,
            "min_ped_dist": float(d_ped.min()) if len(d_ped) else np.inf,
        })
    return out


def stack(windows: list[dict]) -> dict[str, np.ndarray]:
    """window dict 목록 → 키마다 (n, ...) 배열."""
    return {k: np.stack([w[k] for w in windows]) for k in windows[0]}
