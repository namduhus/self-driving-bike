"""CTV-Dataset v2.0 (자전거-보행자 상호작용 드론 데이터, CC BY 4.0) → bicycle_il.data.sdd.Track. numpy만 쓴다.

출처: A. Mukbil, Y. Yousif, S. Hossain, J. P. Müller, "CTV-Dataset: A Shared Space Drone Dataset for Cyclist-Road User
Interaction Derived from Campus Experiments", IEEE ITSC 2023, doi:10.1109/ITSC57777.2023.10422465. 라이선스 CC BY 4.0.

원자료: transformed/<area>/<P그룹>_<세부>_<시나리오>_<클립>.csv, 열 frame,id,class,tl_x,tl_y,br_x,br_y.
    좌표는 이미 미터이고 배경 이미지(1920 × 960 px, 24 px/m → 80 × 40 m)의 픽셀 축을 따른다(y 아래 방향).
    → SDD와 같게 X = 중심 x, Y = −중심 y (오른손 좌표, 반시계 +). 29.97 fps.
클래스: 1 보행자 → Pedestrian, 2 자전거 → Biker, 3 차 → Car (bicycle_il.data.sdd.LABELS 번호). −1(미분류)은 버린다.
    한 track 안에서 클래스가 섞이면 다수결로 정한다.
Track.scene = area 이름, Track.video = 클립 이름(예: P2_01_02_03). 클립마다 프레임이 0부터 다시 시작한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bicycle_il.data.sdd import LABELS, Track, tracks_from_rows

CLASS_MAP = {1: LABELS.index("Pedestrian"), 2: LABELS.index("Biker"), 3: LABELS.index("Car")}
FPS = 29.97
PX_PER_M = 24.0  # 배경 이미지 축척 (metadata의 mtopx)


def read_clip(path: str | Path) -> np.ndarray:
    """csv → (n, 7) float64 [frame, id, class, tl_x, tl_y, br_x, br_y]. 빈 파일이면 (0, 7)."""
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return a.reshape(-1, 7)


def clip_tracks(a: np.ndarray, area: str, clip: str, max_gap: int) -> list[Track]:
    """read_clip 결과 → Track 목록 (끊김 > max_gap 프레임에서 분할, 그 이하는 선형 보간)."""
    a = a[a[:, 2] > 0]
    if len(a) == 0:
        return []
    label = np.zeros(len(a), dtype=np.int64)
    for tid in np.unique(a[:, 1]):  # track마다 다수결 클래스
        m = a[:, 1] == tid
        label[m] = CLASS_MAP[int(np.bincount(a[m, 2].astype(np.int64)).argmax())]
    rows = np.zeros((len(a), 10))
    rows[:, 0], rows[:, 1:5], rows[:, 5], rows[:, 9] = a[:, 1], a[:, 3:7], a[:, 0], label  # lost·occluded·generated = 0
    return tracks_from_rows(rows, area, clip, scale=1.0, max_gap=max_gap)


def scenario_code(clip: str) -> str:
    """'P2_01_02_03' → 'P2_01_02' (시나리오 이름 목록의 키)."""
    return "_".join(clip.split("_")[:3])


def load_ctv(root: str | Path, max_gap: int, areas: tuple[str, ...] = ("area1", "area2")) -> list[Track]:
    """transformed/<area>/*.csv 전부 → Track 목록."""
    root = Path(root)
    tracks = []
    for area in areas:
        for f in sorted((root / "transformed" / area).glob("*.csv")):
            tracks += clip_tracks(read_clip(f), area, f.stem, max_gap)
    return tracks
