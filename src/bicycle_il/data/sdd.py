"""SDD(Stanford Drone Dataset) 주석 로드·정리·좌표 변환·평활화 (4a). numpy·scipy만 쓴다 (Isaac·torch 비의존).

원자료: OpenTraj ``datasets/SDD/<scene>/video<k>/annotations.txt``. 공백으로 구분한 10열 (SDD README)
    track_id xmin ymin xmax ymax frame lost occluded generated "label"
    lost = 1: 화면 밖 → 버린다. generated = 1: 보간값 (98%. 사람이 찍은 키프레임은 약 1 s 간격, 그 사이는 거의 직선·등속)

좌표 (미터, 오른손 좌표계)
    픽셀은 x 오른쪽, y 아래다. bbox 중심 (cx, cy)를 X = cx·s, Y = −cy·s로 바꾼다 (s = m/pixel, estimated_scales.yaml).
    그래서 X 오른쪽, Y 위, 진행 방향 ψ = atan2(Ẏ, Ẋ)는 반시계가 +, 곡률 κ는 왼쪽으로 돌면 +.
시간
    프레임 간격 1/fps. fps 30은 SDD 문서에 없어 기억 기반이다(확인 필요). scale과 함께 보행자 속도로 검증한다(분석 B).
평활화
    Savitzky–Golay(창 W 프레임, 차수 p)로 위치와 1·2차 도함수를 같이 구한다. 보간 때문에 W가 키프레임 간격(약 1 s)보다 짧으면
    곡률이 키프레임에 몰려 튄다. 그래서 곡률·필요 기울기는 창을 바꿔 가며 민감도를 같이 본다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

LABELS = ("Pedestrian", "Biker", "Skater", "Cart", "Car", "Bus")  # 정수 코드 = 순서 (주변 agent 클래스 입력에도 같은 코드)
G = 9.81


@dataclass
class Track:
    """한 물체의 끊김 없는 구간 하나. 배열 길이 n은 같고, frame은 1씩 증가한다."""

    scene: str
    video: str
    track_id: int
    label: int  # LABELS 인덱스
    frame: np.ndarray  # (n,) int64
    xy: np.ndarray  # (n, 2) float64 [m], 오른손 좌표 (모듈 docstring)
    generated: np.ndarray  # (n,) bool, 보간값
    occluded: np.ndarray  # (n,) bool

    @property
    def name(self) -> str:
        return f"{self.scene}/{self.video}#{self.track_id}"

    def __len__(self) -> int:
        return len(self.frame)


def parse_annotations(path: str | Path) -> np.ndarray:
    """annotations.txt → (rows, 10) int64. 마지막 열은 LABELS 인덱스. 영상 하나(최대 약 90만 줄)를 한 번에 읽는다."""
    text = Path(path).read_text()
    for i, name in enumerate(LABELS):
        text = text.replace(f'"{name}"', str(i))
    return np.array(text.split(), dtype=np.int64).reshape(-1, 10)


def tracks_from_rows(rows: np.ndarray, scene: str, video: str, scale: float, max_gap: int) -> list[Track]:
    """lost 행을 버리고, track마다 프레임 순으로 정렬해 끊김(> max_gap 프레임)에서 나눈다. 끊김 이하 빈 프레임은 선형 보간한다.

    rows: parse_annotations 결과 (rows, 10). 좌표 열은 실수여도 된다(이미 미터인 데이터는 scale = 1). 반환 Track의 frame은
    빈틈없이 1씩 증가한다. 좌표는 X = cx·scale, Y = −cy·scale (y 아래 방향 → 오른손 좌표).
    """
    rows = rows[rows[:, 6] == 0]
    out = []
    for tid in np.unique(rows[:, 0]):
        r = rows[rows[:, 0] == tid]
        r = r[np.argsort(r[:, 5], kind="stable")]
        r = r[np.concatenate([[True], np.diff(r[:, 5]) > 0])]  # 같은 프레임 중복 제거
        cuts = np.flatnonzero(np.diff(r[:, 5]) > max_gap) + 1
        for seg in np.split(r, cuts):
            if len(seg) < 2:
                continue
            f = seg[:, 5].astype(np.int64)
            full = np.arange(f[0], f[-1] + 1)
            cx = (seg[:, 1] + seg[:, 3]) / 2.0
            cy = (seg[:, 2] + seg[:, 4]) / 2.0
            xy = np.stack([np.interp(full, f, cx) * scale, -np.interp(full, f, cy) * scale], axis=-1)
            gen = np.ones(len(full), dtype=bool)  # 끊김을 메운 프레임도 보간값
            gen[f - f[0]] = seg[:, 8] == 1
            occ = np.zeros(len(full), dtype=bool)
            occ[f - f[0]] = seg[:, 7] == 1
            out.append(Track(scene, video, int(tid), int(seg[0, 9]), full, xy, gen, occ))
    return out


def load_sdd(root: str | Path, scales: dict, exclude: list[str], max_gap: int) -> list[Track]:
    """모든 영상 → Track 목록. scales: estimated_scales.yaml 내용. exclude: ["hyang/video13", ...]."""
    root = Path(root)
    tracks = []
    for ann in sorted(root.glob("*/video*/annotations.txt")):
        scene, video = ann.parent.parent.name, ann.parent.name
        if f"{scene}/{video}" in exclude:
            continue
        tracks += tracks_from_rows(parse_annotations(ann), scene, video, float(scales[scene][video]["scale"]), max_gap)
    return tracks


@dataclass
class Kinematics:
    """평활한 궤적과 도함수. 모두 (n,) 또는 (n, 2), 단위 m, s, rad."""

    xy: np.ndarray  # 평활한 위치
    vel: np.ndarray  # (n, 2) [m/s]
    acc: np.ndarray  # (n, 2) [m/s²]
    speed: np.ndarray  # [m/s]
    heading: np.ndarray  # ψ [rad], 반시계 +
    kappa: np.ndarray  # [1/m], 왼쪽 +. speed < min_speed이면 nan
    accel_long: np.ndarray  # 진행 방향 가속도 [m/s²]

    def phi_req(self) -> np.ndarray:
        """그 곡률을 그 속도로 돌 때 필요한 기울기 |φ| = atan(v²|κ| / g) [rad] (정상 선회 점질량 근사)."""
        return np.arctan(self.speed**2 * np.abs(self.kappa) / G)


def kinematics(xy: np.ndarray, fps: float, window: int, order: int, min_speed: float) -> Kinematics:
    """Savitzky–Golay로 위치·속도·가속도 → 속도, 진행 방향, 곡률 κ = (ẋÿ − ẏẍ) / v³.

    xy: (n, 2) [m], n ≥ window. window: 홀수 프레임 수. min_speed [m/s] 미만에서는 κ를 nan으로 둔다(방향이 정의되지 않음).
    """
    dt = 1.0 / fps
    p = savgol_filter(xy, window, order, axis=0)
    v = savgol_filter(xy, window, order, deriv=1, delta=dt, axis=0)
    a = savgol_filter(xy, window, order, deriv=2, delta=dt, axis=0)
    speed = np.linalg.norm(v, axis=-1)
    cross = v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(speed >= min_speed, cross / speed**3, np.nan)
        along = np.where(speed > 0, (v * a).sum(-1) / speed, 0.0)
    return Kinematics(p, v, a, speed, np.arctan2(v[:, 1], v[:, 0]), kappa, along)


def odd_window(seconds: float, fps: float) -> int:
    """창 길이 [s] → 가장 가까운 홀수 프레임 수 (≥ 5)."""
    n = int(round(seconds * fps))
    return max(5, n + 1 if n % 2 == 0 else n)


def chord_speed(track: Track, fps: float, span: int) -> np.ndarray:
    """평활하지 않은 위치로 span 프레임 사이 평균 속도 (n − span,) [m/s]. ID switch 같은 순간 이동을 찾는 데 쓴다.

    한 프레임 차분은 픽셀 반올림(1 px × 30 fps × 0.04 m/px ≈ 1.2 m/s)과 키프레임 꺾임이 지배해서 쓰지 않는다.
    """
    if len(track) <= span:
        return np.zeros(0)
    return np.linalg.norm(track.xy[span:] - track.xy[:-span], axis=-1) * fps / span
