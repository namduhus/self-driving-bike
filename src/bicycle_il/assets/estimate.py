"""부품 목록으로 Meijaard 2007 benchmark 파라미터를 추정한다 (관성 측정값이 없는 자전거용).

각 부품을 질량 + 위치 + 단순 형상(점, 상자, 막대, 고리, 원판)으로 보고, 강체(B 뒷 차체, H 핸들·포크, R·F 바퀴)마다
질량중심을 구한 뒤 평행축 정리로 관성을 더한다. 측정값보다 거칠다. 결과는 "추정"으로 다룬다.

좌표 (부품 입력): 기준 자세(직립, 조향 0)에서 뒷바퀴 접지점 기준. x 전방 [m], height 지면 위 높이 [m].
좌표 (출력): Meijaard 규약(x 전방, z 아래 → z = −height). I_xz는 표준 텐서 성분(−∫xz dm). bicycle.py와 같다.

형상별 자체 관성 (질량중심 기준, Meijaard 축)
    point                0
    box  size [lx, ly, lz]          Ixx = m(ly²+lz²)/12, Iyy = m(lx²+lz²)/12, Izz = m(lx²+ly²)/12
    rod  length L, axis "steer"|"x"|"y"|"z"    I = mL²/12 (𝟙 − u uᵀ). steer = 조향축 위쪽 방향 (−sin λ, 0, −cos λ)
    ring radius r (바퀴 축 y)       Iyy = m r², Ixx = Izz = m r²/2
    disk radius r (바퀴 축 y)       Iyy = m r²/2, Ixx = Izz = m r²/4
바퀴(R, F)는 부품을 모두 바퀴 중심에 둔다(축대칭). 출력은 질량, 지름축 관성 Ixx, 회전축 관성 Iyy.
"""

from __future__ import annotations

import math

import numpy as np

from bicycle_il.dynamics.whipple import BenchmarkParams


def _axis(name: str, lam: float) -> np.ndarray:
    return {"steer": np.array([-math.sin(lam), 0.0, -math.cos(lam)]), "x": np.array([1.0, 0, 0]),
            "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}[name]


def own_inertia(part: dict, lam: float) -> np.ndarray:
    """부품 자체 관성 텐서 (3, 3), 질량중심 기준, Meijaard 축."""
    m, shape = float(part["mass"]), part.get("shape", "point")
    if shape == "point":
        return np.zeros((3, 3))
    if shape == "box":
        lx, ly, lz = part["size"]
        return np.diag([m * (ly**2 + lz**2), m * (lx**2 + lz**2), m * (lx**2 + ly**2)]) / 12.0
    if shape == "rod":
        u = _axis(part.get("axis", "steer"), lam)
        return m * part["length"] ** 2 / 12.0 * (np.eye(3) - np.outer(u, u))
    if shape == "ring":
        r2 = part["radius"] ** 2
        return np.diag([m * r2 / 2, m * r2, m * r2 / 2])
    if shape == "disk":
        r2 = part["radius"] ** 2
        return np.diag([m * r2 / 4, m * r2 / 2, m * r2 / 4])
    raise ValueError(f"알 수 없는 형상: {shape}")


def combine(parts: list[dict], lam: float) -> tuple[float, np.ndarray, np.ndarray]:
    """부품들 → (질량, 질량중심 (3,) Meijaard 좌표, 관성 텐서 (3, 3) 질량중심 기준).

    평행축: I += m (|d|² 𝟙 − d dᵀ). 비대각 성분이 −m·dx·dz가 되어 add_equipment의 규약과 같다.
    """
    m = sum(float(p["mass"]) for p in parts)
    pos = np.array([[p.get("x", 0.0), 0.0, -p.get("height", 0.0)] for p in parts], dtype=float)
    ms = np.array([float(p["mass"]) for p in parts])
    com = (ms[:, None] * pos).sum(0) / m
    inertia = np.zeros((3, 3))
    for p, mi, ri in zip(parts, ms, pos):
        d = ri - com
        inertia += own_inertia(p, lam) + mi * (d @ d * np.eye(3) - np.outer(d, d))
    return m, com, inertia


def estimate_params(cfg: dict) -> BenchmarkParams:
    """{geometry: {w, c, lam_deg, rR, rF, g}, bodies: {B: [...], H: [...]}, wheels: {R: [...], F: [...]}} → 파라미터."""
    g = cfg["geometry"]
    lam = math.radians(g["lam_deg"])
    out = {"w": g["w"], "c": g["c"], "lam": lam, "g": g.get("g", 9.81), "rR": g["rR"], "rF": g["rF"]}
    for b in ("B", "H"):
        m, com, inertia = combine(cfg["bodies"][b], lam)
        out |= {f"m{b}": m, f"x{b}": com[0], f"z{b}": com[2], f"I{b}xx": inertia[0, 0], f"I{b}yy": inertia[1, 1],
                f"I{b}zz": inertia[2, 2], f"I{b}xz": inertia[0, 2]}
    for w in ("R", "F"):
        parts = [{**p, "x": 0.0, "height": 0.0} for p in cfg["wheels"][w]]  # 바퀴 부품은 모두 중심에
        m, _, inertia = combine(parts, lam)
        out |= {f"m{w}": m, f"I{w}xx": inertia[0, 0], f"I{w}yy": inertia[1, 1]}
    return BenchmarkParams(**{k: float(v) for k, v in out.items()})


def body_report(cfg: dict) -> dict:
    """강체별 질량·부품 수와 전체 질량 (기록용)."""
    rep = {b: {"mass": sum(p["mass"] for p in cfg["bodies"][b]), "parts": [p["name"] for p in cfg["bodies"][b]]}
           for b in ("B", "H")}
    rep |= {w: {"mass": sum(p["mass"] for p in cfg["wheels"][w]), "parts": [p["name"] for p in cfg["wheels"][w]]}
            for w in ("R", "F")}
    rep["total_mass"] = sum(v["mass"] for v in rep.values())
    return rep
