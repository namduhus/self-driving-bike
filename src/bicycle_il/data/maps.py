"""정적 지도: 통행 기록 지도(모든 agent가 지나간 곳 = 주행 가능)와 ego frame crop. numpy·scipy만 쓴다.

좌표 (bicycle_il.data.sdd와 같음): 미터, X 오른쪽, Y 위. 영상 한 장이 덮는 범위는 X ∈ [0, W_px·s], Y ∈ [−H_px·s, 0].
격자 GridMap.grid[row, col] (uint8, 1 = 주행 가능)
    col = floor((X − x0) / res),  row = floor((Y − y0) / res)  → row가 커지면 Y가 커진다(위쪽). 이미지와 위아래가 반대다
ego crop out[i, j] (H × W)
    i: 진행 방향 x_e = −back + (i + 0.5)·(front + back)/H  (i가 커지면 앞)
    j: 왼쪽 방향 y_e = −side + (j + 0.5)·2·side/W           (j가 커지면 왼쪽)
    월드 = 위치 + R(ψ)·[x_e, y_e]. 지도 밖은 0(주행 불가)으로 본다.
누출 주의: 시험 window가 있는 시간 구간의 궤적으로 지도를 만들면 정답 경로가 지도에 새겨진다. build_occupancy에 넘기는
점은 학습에 쓰지 않는 시간 구간에서만 고른다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation


@dataclass
class GridMap:
    grid: np.ndarray  # (rows, cols) uint8, 1 = 주행 가능
    x0: float  # [m] col 0의 왼쪽 경계
    y0: float  # [m] row 0의 아래 경계
    res: float  # [m/cell]

    def lookup(self, xy: np.ndarray) -> np.ndarray:
        """(..., 2) [m] → (...,) uint8. 지도 밖은 0."""
        col = np.floor((xy[..., 0] - self.x0) / self.res).astype(np.int64)
        row = np.floor((xy[..., 1] - self.y0) / self.res).astype(np.int64)
        inside = (row >= 0) & (row < self.grid.shape[0]) & (col >= 0) & (col < self.grid.shape[1])
        out = np.zeros(xy.shape[:-1], dtype=np.uint8)
        out[inside] = self.grid[row[inside], col[inside]]
        return out


def build_occupancy(points_xy: np.ndarray, width_m: float, height_m: float, res: float, dilate_m: float) -> GridMap:
    """지나간 점 (n, 2) [m]을 격자에 찍고 dilate_m만큼 넓힌다. 영상 범위: X ∈ [0, width_m], Y ∈ [−height_m, 0]."""
    rows, cols = int(np.ceil(height_m / res)), int(np.ceil(width_m / res))
    gm = GridMap(np.zeros((rows, cols), dtype=np.uint8), 0.0, -height_m, res)
    col = np.floor((points_xy[:, 0] - gm.x0) / res).astype(np.int64)
    row = np.floor((points_xy[:, 1] - gm.y0) / res).astype(np.int64)
    ok = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    gm.grid[row[ok], col[ok]] = 1
    r = int(round(dilate_m / res))
    if r > 0:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        gm.grid = binary_dilation(gm.grid, structure=(xx**2 + yy**2) <= r * r).astype(np.uint8)
    return gm


def ego_points(front: float, back: float, side: float, hw: tuple[int, int]) -> np.ndarray:
    """ego crop의 셀 중심 (H, W, 2) [m] (모듈 docstring 규약)."""
    h, w = hw
    xe = -back + (np.arange(h) + 0.5) * (front + back) / h
    ye = -side + (np.arange(w) + 0.5) * 2 * side / w
    return np.stack(np.meshgrid(xe, ye, indexing="ij"), axis=-1)


def crop_ego(gm: GridMap, pos: np.ndarray, heading: float, pts: np.ndarray) -> np.ndarray:
    """위치 pos (2,), 진행 방향 heading [rad]에서 본 지도 (H, W) uint8. pts = ego_points(...)."""
    c, s = np.cos(heading), np.sin(heading)
    world = pos + pts @ np.array([[c, s], [-s, c]])  # [x_e, y_e] @ R(ψ)ᵀ = R(ψ)·[x_e, y_e]
    return gm.lookup(world)


def count_grid(points_xy: np.ndarray, width_m: float, height_m: float, res: float) -> np.ndarray:
    """점 (n, 2) [m]을 격자에 센 것 (rows, cols) int32. 좌표 규약은 build_occupancy와 같다 (x0 = 0, y0 = −height_m)."""
    rows, cols = int(np.ceil(height_m / res)), int(np.ceil(width_m / res))
    col = np.floor(points_xy[:, 0] / res).astype(np.int64)
    row = np.floor((points_xy[:, 1] + height_m) / res).astype(np.int64)
    ok = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
    g = np.zeros((rows, cols), dtype=np.int32)
    np.add.at(g, (row[ok], col[ok]), 1)
    return g


def occupancy_from_counts(counts: np.ndarray, height_m: float, res: float, dilate_m: float) -> GridMap:
    """count_grid 결과(빼기를 한 뒤일 수 있음) → 1 칸 이상 지나간 곳을 dilate_m만큼 넓힌 GridMap."""
    grid = (counts > 0).astype(np.uint8)
    r = int(round(dilate_m / res))
    if r > 0:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        grid = binary_dilation(grid, structure=(xx**2 + yy**2) <= r * r).astype(np.uint8)
    return GridMap(grid, 0.0, -height_m, res)
