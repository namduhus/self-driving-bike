"""엔진(MuJoCo, Isaac PhysX, Newton)과 무관한 자전거 궤적 파일 형식 (npz).

GPU에서는 시뮬레이션만 돌려 이 형식으로 저장하고, 고유값 추정과 그림은 어디서든 같은 분석 코드로 한다.

    TrajectorySet
        v        (N,)        전진 속도 [m/s]
        pert_id  (N,)        int. 섭동 목록(meta["perturbations"])의 번호. 예시 궤적은 −1
        t        (T,)        기록 시각 [s]. 섭동(조향 펄스 포함)이 끝난 순간이 0
        x        (N, T, 4)   [φ, δ, φ̇, δ̇] [rad, rad, rad/s, rad/s]. 넘어진 뒤 등 기록이 없는 칸은 NaN

    파일: fit_* (고유값 추정용), ex_* (φ(t) 예시용, 없을 수 있음), meta_json (엔진, 자전거, 설정 등)
    상태 정의와 부호는 bicycle_il.sim.mujoco_bicycle 모듈 docstring과 같다 (Meijaard 규약).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TrajectorySet:
    v: np.ndarray
    pert_id: np.ndarray
    t: np.ndarray
    x: np.ndarray

    def __post_init__(self):
        n, T = len(self.v), len(self.t)
        if self.x.shape != (n, T, 4) or self.pert_id.shape != (n,):
            raise ValueError(f"shape 불일치: v {self.v.shape}, pert_id {self.pert_id.shape}, t {self.t.shape}, "
                             f"x {self.x.shape}")

    def valid(self) -> np.ndarray:
        """(N, T) bool. 기록이 있는 칸."""
        return np.isfinite(self.x).all(axis=-1)


def speed_grid(spec) -> np.ndarray:
    """{min, max, step} 하나 또는 여러 구간의 목록 → 정렬된 고유 속도 [m/s]"""
    segs = spec if isinstance(spec, list) else [spec]
    v = np.concatenate([np.arange(g["min"], g["max"] + 1e-9, g["step"]) for g in segs])
    return np.unique(np.round(v, 6))


def pad(xs: list[np.ndarray], T: int) -> np.ndarray:
    """길이가 다른 (T_i, 4) 궤적들을 (N, T, 4)로. 모자란 칸은 NaN."""
    out = np.full((len(xs), T, 4), np.nan)
    for i, x in enumerate(xs):
        out[i, : min(T, len(x))] = x[:T]
    return out


def save_npz(path: str | Path, fit: TrajectorySet, meta: dict, examples: TrajectorySet | None = None) -> None:
    arrays = {f"fit_{k}": getattr(fit, k) for k in ("v", "pert_id", "t", "x")}
    if examples is not None:
        arrays |= {f"ex_{k}": getattr(examples, k) for k in ("v", "pert_id", "t", "x")}
    np.savez_compressed(path, meta_json=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)


def load_npz(path: str | Path) -> tuple[TrajectorySet, TrajectorySet | None, dict]:
    with np.load(path) as z:
        meta = json.loads(str(z["meta_json"]))
        fit = TrajectorySet(*(z[f"fit_{k}"] for k in ("v", "pert_id", "t", "x")))
        ex = TrajectorySet(*(z[f"ex_{k}"] for k in ("v", "pert_id", "t", "x"))) if "ex_v" in z else None
    return fit, ex, meta
