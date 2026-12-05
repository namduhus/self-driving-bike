"""전역 경로 탐색: 주행 가능 격자(bicycle_il.data.maps.GridMap) 위 A*, 경로를 따라 중간 목표점 고르기.

좌표: GridMap과 같음 (미터, X 오른쪽, Y 위, grid[row, col], row = floor((Y − y0)/res), col = floor((X − x0)/res)).
비용: 8방향 이웃, 한 칸 이동 비용 = 거리 × (1 + 가장자리 비용). 가장자리 비용 = w · max(0, 1 − d / d0),
    d = 가장 가까운 주행 불가 칸까지 거리 [m]. 길 가운데를 따르게 해서 경로가 통행 기록 지도의 가장자리를 긁지 않게 한다.
경로 다듬기: 칸 중심을 잇고, 이동 평균으로 계단을 펴고, 약 resample_m 간격으로 다시 뽑는다. 시작·끝 점은 그대로.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from bicycle_il.data.maps import GridMap

_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def edge_cost(free: np.ndarray, res: float, weight: float, d0: float) -> np.ndarray:
    """가장자리 비용 (rows, cols) ≥ 0. free: (rows, cols) bool."""
    d = distance_transform_edt(free) * res
    return weight * np.clip(1.0 - d / d0, 0.0, 1.0)


def snap(free: np.ndarray, rc: tuple[int, int]) -> tuple[int, int]:
    """칸 rc에서 가장 가까운 주행 가능 칸 (격자 밖이면 안으로 자른 뒤)."""
    r = int(np.clip(rc[0], 0, free.shape[0] - 1))
    c = int(np.clip(rc[1], 0, free.shape[1] - 1))
    if free[r, c]:
        return r, c
    _, (ri, ci) = distance_transform_edt(~free, return_indices=True)
    return int(ri[r, c]), int(ci[r, c])


def astar(free: np.ndarray, start: tuple[int, int], goal: tuple[int, int], cost: np.ndarray | None = None) -> list | None:
    """8방향 A*. free (rows, cols) bool, start·goal (row, col)은 주행 가능 칸이어야 한다. → 칸 목록 (시작 … 끝) 또는 None."""
    rows, cols = free.shape
    extra = np.zeros(free.shape) if cost is None else cost
    h = lambda r, c: math.hypot(r - goal[0], c - goal[1])  # noqa: E731  (비용 ≥ 거리라 admissible)
    g = {start: 0.0}
    parent = {start: None}
    heap = [(h(*start), 0.0, start)]
    done = set()
    while heap:
        _, gc, cur = heapq.heappop(heap)
        if cur in done:
            continue
        if cur == goal:
            out = []
            while cur is not None:
                out.append(cur)
                cur = parent[cur]
            return out[::-1]
        done.add(cur)
        r, c = cur
        for dr, dc in _NB:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or not free[nr, nc] or (nr, nc) in done:
                continue
            step = math.hypot(dr, dc) * (1.0 + 0.5 * (extra[r, c] + extra[nr, nc]))
            ng = gc + step
            if ng < g.get((nr, nc), math.inf):
                g[(nr, nc)] = ng
                parent[(nr, nc)] = cur
                heapq.heappush(heap, (ng + h(nr, nc), ng, (nr, nc)))
    return None


@dataclass
class Route:
    """전역 경로 (P, 2) [m]와 누적 호 길이 s (P,)."""

    xy: np.ndarray
    s: np.ndarray

    @classmethod
    def from_points(cls, xy: np.ndarray) -> "Route":
        xy = np.asarray(xy, dtype=np.float64)
        return cls(xy, np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=-1))]))

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def point_at(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.length))
        return np.array([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])

    def project(self, p: np.ndarray, s_prev: float | None = None, back_m: float = 5.0, ahead_m: float = 20.0) -> float:
        """점 p (2,)를 경로에 투영한 호 길이. s_prev가 있으면 [s_prev − back_m, s_prev + ahead_m] 구간에서만 찾는다(되돌아오는 길에서 건너뛰지 않게)."""
        seg_a, seg_b = self.xy[:-1], self.xy[1:]
        d = seg_b - seg_a
        L2 = np.maximum((d**2).sum(-1), 1e-12)
        t = np.clip(((p - seg_a) * d).sum(-1) / L2, 0.0, 1.0)
        q = seg_a + t[:, None] * d
        dist = np.linalg.norm(q - p, axis=-1)
        s_q = self.s[:-1] + t * np.sqrt(L2)
        if s_prev is not None:
            dist = np.where((s_q >= s_prev - back_m) & (s_q <= s_prev + ahead_m), dist, np.inf)
            if not np.isfinite(dist).any():
                return float(s_prev)
        return float(s_q[int(np.argmin(dist))])

    def slice_from(self, s0: float, length: float, step: float = 1.0) -> np.ndarray:
        """s0부터 length까지 step 간격의 점 (n, 2) (경로 끝에서 자름)."""
        s = np.arange(s0, min(s0 + length, self.length) + 1e-9, step)
        if len(s) == 0 or s[-1] < min(s0 + length, self.length) - 1e-6:
            s = np.append(s, min(s0 + length, self.length))
        return np.stack([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])], axis=-1)


def plan_route(gm: GridMap, start_xy: np.ndarray, goal_xy: np.ndarray, edge_weight: float, edge_d0: float,
               smooth_cells: int = 5, resample_m: float = 1.0, cost: np.ndarray | None = None) -> Route | None:
    """시작 → 목표 전역 경로. 두 점은 가장 가까운 주행 가능 칸으로 옮겨 A*를 돌리고, 결과 앞뒤에 원래 두 점을 붙인다. 길이 없으면 None.
    cost: 같은 격자로 여러 번 부를 때 미리 계산한 edge_cost(free, res, edge_weight, edge_d0) (없으면 매번 계산)."""
    free = gm.grid.astype(bool)
    to_rc = lambda p: (int(math.floor((p[1] - gm.y0) / gm.res)), int(math.floor((p[0] - gm.x0) / gm.res)))  # noqa: E731
    a, b = snap(free, to_rc(start_xy)), snap(free, to_rc(goal_xy))
    cells = astar(free, a, b, edge_cost(free, gm.res, edge_weight, edge_d0) if cost is None else cost)
    if cells is None:
        return None
    rc = np.array(cells, dtype=np.float64)
    pts = np.stack([gm.x0 + (rc[:, 1] + 0.5) * gm.res, gm.y0 + (rc[:, 0] + 0.5) * gm.res], axis=-1)
    if len(pts) > smooth_cells:  # 이동 평균 (끝은 짧은 창)
        k = smooth_cells // 2
        sm = np.array([pts[max(0, i - k):i + k + 1].mean(0) for i in range(len(pts))])
        pts = sm
    pts = np.concatenate([np.asarray(start_xy, float)[None], pts, np.asarray(goal_xy, float)[None]])
    r = Route.from_points(pts)
    n = max(2, int(math.ceil(r.length / resample_m)) + 1)
    return Route.from_points(r.slice_from(0.0, r.length, r.length / (n - 1)))
