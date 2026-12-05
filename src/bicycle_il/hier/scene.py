"""SDD 영상 하나를 닫힌 루프 장면으로: 다른 사람들 재생, 자기 track을 뺀 통행 기록 지도, 경로 판단 입력 window.

좌표·시간 (bicycle_il.data.sdd, bicycle_il.data.windows와 같음)
    미터, X 오른쪽, Y 위 (영상 y 아래를 뒤집은 오른손 좌표). 절대 격자 m = 프레임 · hz / fps (4 Hz). 재생 시각 t [s] ↔ m0 + t · hz.
에피소드 (episodes_for_video)
    사람 자전거 track 하나에서 넘겨받는 시점 m0 = 과거 T_p개가 있고 속도 ≥ v_start, |κ| ≤ kappa_start인 첫 표본 (똑바로 선 채 출발).
    주인 위치 = 그 track의 마지막 표본. 그 사람은 재생에서 뺀다 (무인 자전거가 대신한다).
지도: 영상의 모든 track 점(30 fps 원래 위치)에서 자기 track 점을 뺀 통행 기록 지도 (교차 반반은 쓰지 않음: 학습 지도보다 조금 촘촘).
window (planner_window): bicycle_il.data.windows.make_windows와 같은 규칙의 경로 판단 입력 (과거·ego 상태·goal·주변 agent).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from bicycle_il.data.maps import GridMap, count_grid, occupancy_from_counts
from bicycle_il.data.sdd import kinematics, odd_window, parse_annotations, tracks_from_rows
from bicycle_il.data.windows import Sampled, VideoIndex, WindowSpec, sample_track, to_ego


@dataclass
class VideoScene:
    scene: str
    video: str
    index: VideoIndex  # 모든 track의 4 Hz 표본
    width_m: float
    height_m: float
    counts: np.ndarray  # (rows, cols) 모든 track 점 수 (지도 만들기용)
    raw_xy: dict = field(default_factory=dict)  # 표본 번호 k → 그 track의 원래 점 (n, 2) (자기 track 빼기용)
    image: Path | None = None


def load_video(root: str | Path, scene: str, video: str, scale: float, fps: float, hz: float, max_gap: int, smooth_s: float,
               smooth_order: int, min_speed: float, res: float) -> VideoScene:
    root = Path(root)
    tracks = tracks_from_rows(parse_annotations(root / scene / video / "annotations.txt"), scene, video, scale, max_gap)
    w = odd_window(smooth_s, fps)
    samples, raw = [], {}
    for t in tracks:
        kin = kinematics(t.xy, fps, w, smooth_order, min_speed) if len(t) >= w else None
        s = sample_track(t, fps, hz, kin)
        if s is not None:
            raw[len(samples)] = t.xy
            samples.append(s)
    img = root / scene / video / "reference.jpg"
    wpx, hpx = Image.open(img).size
    W, H = wpx * scale, hpx * scale
    counts = count_grid(np.concatenate([t.xy for t in tracks]), W, H, res)
    return VideoScene(scene, video, VideoIndex(samples), W, H, counts, raw, img)


def map_without(vs: VideoScene, k_ego: int, res: float, dilate_m: float) -> GridMap:
    """자기 track(표본 k_ego)의 점을 뺀 통행 기록 지도."""
    own = count_grid(vs.raw_xy[k_ego], vs.width_m, vs.height_m, res)
    return occupancy_from_counts(vs.counts - own, vs.height_m, res, dilate_m)


@dataclass(frozen=True)
class Episode:
    """넘겨받는 사람 자전거 track 하나."""

    key: str  # "scene/video#track_id@m0"
    k_ego: int  # VideoIndex 표본 번호
    i0: int  # 넘겨받는 표본 번호 (Sampled 안)
    m0: int
    start_xy: np.ndarray  # (2,) [m]
    start_psi: float
    v0: float  # 사람 속도 [m/s]
    owner_xy: np.ndarray  # (2,) 사람 track 마지막 점
    human_past: np.ndarray  # (T_p, 2) 월드, m0 − T_p + 1 … m0
    human_future: np.ndarray  # (L, 2) 월드, m0 … 끝 (사람이 실제로 간 길)
    human_duration_s: float
    human_length_m: float


def episodes_for_video(vs: VideoScene, spec: WindowSpec, v_start: float, kappa_start: float, min_length_m: float,
                       min_duration_s: float) -> list[Episode]:
    out = []
    for k, s in enumerate(vs.index.samples):
        if s.track.label != 1 or not np.isfinite(s.heading).any():
            continue
        ok = np.flatnonzero((np.arange(len(s.m)) >= spec.past - 1) & (np.nan_to_num(s.speed) >= v_start)
                            & (np.abs(np.nan_to_num(s.kappa, nan=np.inf)) <= kappa_start) & np.isfinite(s.heading))
        if not len(ok):
            continue
        i0 = int(ok[0])
        fut = s.xy[i0:]
        length = float(np.linalg.norm(np.diff(fut, axis=0), axis=-1).sum())
        dur = (len(s.m) - 1 - i0) / spec.hz
        if length < min_length_m or dur < min_duration_s:
            continue
        out.append(Episode(f"{vs.scene}/{vs.video}#{s.track.track_id}@{int(s.m[i0])}", k, i0, int(s.m[i0]), s.xy[i0].copy(),
                           float(s.heading[i0]), float(s.speed[i0]), s.xy[-1].copy(), s.xy[i0 - spec.past + 1:i0 + 1].copy(),
                           fut.copy(), dur, length))
    return out


def agents_at(index: VideoIndex, m: float, exclude_k: int) -> tuple[np.ndarray, np.ndarray]:
    """실수 격자 시각 m에 있는 다른 agent 위치 (n, 2)와 클래스 (n,). 정수 격자 사이는 두 표본이 모두 있는 agent만 선형 보간."""
    m_lo = int(math.floor(m))
    f = m - m_lo
    k0, x0 = index.at(m_lo)
    if f < 1e-9:
        keep = k0 != exclude_k
        return x0[keep], np.array([index.samples[k].track.label for k in k0[keep]], dtype=np.int64)
    k1, x1 = index.at(m_lo + 1)
    both, i0, i1 = np.intersect1d(k0, k1, return_indices=True)
    keep = both != exclude_k
    xy = (1 - f) * x0[i0[keep]] + f * x1[i1[keep]]
    return xy, np.array([index.samples[k].track.label for k in both[keep]], dtype=np.int64)


def planner_window(index: VideoIndex, exclude_k: int, m0: int, past_xy: np.ndarray, p0: np.ndarray, psi: float, speed: float,
                   kappa: float, goal_xy: np.ndarray, spec: WindowSpec, *, include_neighbor_keys: bool = False) -> dict:
    """경로 판단 입력 window 하나 (배치 축 없음). make_windows와 같은 규칙.

    past_xy (T_p, 2): 월드, m0 − T_p + 1 … m0 (현재 포함). p0 (2,), psi: 지금 위치·진행 방향 (ego frame 원점·+x).
    → {past, ego_state, goal, nb_past, nb_past_valid, nb_mask, nb_class} (모두 ego frame, float32 / bool / int64)
    """
    n, tp = spec.n_neighbors, spec.past
    ks, xys = index.at(m0)
    others = ks != exclude_k
    ks, xys = ks[others], xys[others]
    rel = to_ego(xys, p0, psi)
    dist = np.linalg.norm(rel, axis=-1)
    cls = np.array([index.samples[k].track.label for k in ks], dtype=np.int64)
    near = np.argsort(dist)[:n]
    near = near[dist[near] <= spec.radius]
    nb_past, nb_pv = np.zeros((n, tp, 2), np.float32), np.zeros((n, tp), bool)
    nb_cls, nb_mask = np.zeros(n, np.int64), np.zeros(n, bool)
    ms_p = np.arange(m0 - tp + 1, m0 + 1)
    for a, j in enumerate(near):
        pp, ok_p = index.positions(int(ks[j]), ms_p)
        nb_past[a], nb_pv[a] = np.where(ok_p[:, None], to_ego(pp, p0, psi), 0.0), ok_p
        nb_cls[a], nb_mask[a] = cls[j], True
    window = {"past": to_ego(np.asarray(past_xy), p0, psi).astype(np.float32),
            "ego_state": np.array([speed, speed * kappa, kappa], np.float32),
            "goal": to_ego(np.asarray(goal_xy), p0, psi).astype(np.float32),
            "nb_past": nb_past, "nb_past_valid": nb_pv, "nb_mask": nb_mask, "nb_class": nb_cls}
    if include_neighbor_keys:
        window["neighbor_keys"] = ks[near]
    return window


def outer_pedestrian_history(index, exclude_k, m, center, psi, inner_radius, outer_radius):
    """Previous/current observations for pedestrian tracks in the extra selector radius."""
    keys, xy = index.at(m)
    distances = np.linalg.norm(xy - center, axis=1)
    ring = (keys != exclude_k) & (distances > inner_radius) & (distances <= outer_radius)
    people = [int(k) for k in keys[ring] if index.samples[k].track.label == 0]
    past = np.zeros((len(people), 2, 2), dtype=np.float32)
    valid = np.zeros((len(people), 2), dtype=bool)
    times = np.array([m - 1, m])
    for i, k in enumerate(people):
        points, valid[i] = index.positions(k, times)
        past[i] = np.where(valid[i, :, None], to_ego(points, center, psi), 0.)
    return past, valid


def human_window(s: Sampled, k_ego: int, index: VideoIndex, i: int, goal_xy: np.ndarray, spec: WindowSpec) -> dict:
    """사람 track의 표본 i를 그대로 쓴 window (planner_window와 make_windows가 같은지 점검용)."""
    return planner_window(index, k_ego, int(s.m[i]), s.xy[i - spec.past + 1:i + 1], s.xy[i], float(s.heading[i]),
                          float(s.speed[i]), float(np.nan_to_num(s.kappa[i])), goal_xy, spec)
