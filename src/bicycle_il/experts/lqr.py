"""속도별 이산 LQR 전문가 (gain scheduling).

제어 규칙:
    T_δ = −K(v) · x,    x = [φ, δ, φ̇, δ̇]  [rad, rad, rad/s, rad/s],  T_δ [N·m]
    부호 규약은 Meijaard 2007 (bicycle_il.dynamics.whipple 참고).

비용 (제어 주기 dt마다 합산):
    J = Σ_k  x_kᵀ Q x_k + R u_k²

Bryson 규칙으로 가중치를 정한다:
    Q = diag(1 / x_max²),  R = 1 / u_max²
    각 항이 허용 최대값에 도달했을 때 비용이 1이 되도록 맞추는 방식이다. 단위가 서로 다른 항을 같은 척도로 만든다.

K(v)는 속도 grid의 각 점에서 이산 Riccati 방정식(DARE)을 풀어 구하고, grid 사이의 속도는 성분별 선형 보간한다.
배열은 numpy float64다. 0-3의 batched 시뮬레이터는 K 표(n_v, 4)를 받아서 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import solve_discrete_are

from bicycle_il.dynamics.whipple import WhippleMatrices, discrete_state_space

STEER = 1  # B 행렬에서 조향 토크 T_δ 열의 인덱스


@dataclass(frozen=True)
class BrysonWeights:
    """Bryson 규칙의 허용 최대값 (SI 단위: rad, rad/s, N·m)."""

    phi_max: float
    delta_max: float
    phi_dot_max: float
    delta_dot_max: float
    torque_max: float

    @classmethod
    def from_degrees(cls, phi_max_deg, delta_max_deg, phi_dot_max_deg_s, delta_dot_max_deg_s, torque_max_nm):
        r = np.deg2rad
        return cls(r(phi_max_deg), r(delta_max_deg), r(phi_dot_max_deg_s), r(delta_dot_max_deg_s), torque_max_nm)

    def Q(self) -> np.ndarray:
        x_max = np.array([self.phi_max, self.delta_max, self.phi_dot_max, self.delta_dot_max])
        return np.diag(1.0 / x_max**2)  # (4, 4)

    def R(self) -> np.ndarray:
        return np.array([[1.0 / self.torque_max**2]])  # (1, 1)


def dlqr(Ad: np.ndarray, Bd: np.ndarray, Q: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """이산 LQR. u = −K x 가 무한 시간 비용 Σ xᵀQx + uᵀRu 를 최소화한다.

    P는 DARE  P = Aᵀ P A − Aᵀ P B (R + Bᵀ P B)⁻¹ Bᵀ P A + Q 의 해이고,
    K = (R + Bᵀ P B)⁻¹ Bᵀ P A 이다.

    Returns:
        K: (m, n), P: (n, n)
    """
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K, P


@dataclass
class GainSchedule:
    """속도 grid 위의 LQR gain 표와 보간.

    v_grid: (n_v,) 오름차순 [m/s]
    K:      (n_v, 4)  각 행이 그 속도의 K(v)
    """

    v_grid: np.ndarray
    K: np.ndarray
    dt: float
    torque_limit: float | None = None  # 조향 토크 포화 [N·m]. None이면 자르지 않는다.

    def gain(self, v) -> np.ndarray:
        """K(v). v가 스칼라면 (4,), shape (N,)이면 (N, 4). grid 밖으로는 외삽하지 않는다."""
        v = np.asarray(v, dtype=float)
        if np.any(v < self.v_grid[0] - 1e-12) or np.any(v > self.v_grid[-1] + 1e-12):
            raise ValueError(f"v={v}가 gain 표 범위 [{self.v_grid[0]}, {self.v_grid[-1]}] 밖이다")
        return np.stack([np.interp(v, self.v_grid, self.K[:, j]) for j in range(self.K.shape[1])], axis=-1)

    def act(self, x, v) -> np.ndarray:
        """T_δ = −K(v)·x. x: (..., 4), v: x의 앞쪽 shape과 같음 → (...,)"""
        u = -np.sum(self.gain(v) * np.asarray(x, dtype=float), axis=-1)
        if self.torque_limit is not None:
            u = np.clip(u, -self.torque_limit, self.torque_limit)
        return u


def build_gain_schedule(
    mats: WhippleMatrices,
    v_grid: np.ndarray,
    dt: float,
    weights: BrysonWeights,
    torque_limit: float | None = None,
) -> GainSchedule:
    Q, R = weights.Q(), weights.R()
    K = np.zeros((len(v_grid), 4))
    for i, v in enumerate(v_grid):
        Ad, Bd = discrete_state_space(mats, v, dt)
        K[i] = dlqr(Ad, Bd[:, STEER : STEER + 1], Q, R)[0][0]
    return GainSchedule(v_grid=np.asarray(v_grid, dtype=float), K=K, dt=dt, torque_limit=torque_limit)


def closed_loop_matrix(mats: WhippleMatrices, v: float, dt: float, K: np.ndarray) -> np.ndarray:
    """Ad − Bd_δ K. 고유값 크기가 모두 1보다 작으면 폐루프가 안정하다. K: (4,) → (4, 4)"""
    Ad, Bd = discrete_state_space(mats, v, dt)
    return Ad - Bd[:, STEER : STEER + 1] @ np.asarray(K).reshape(1, 4)


def spectral_radius(M: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def simulate(
    mats: WhippleMatrices,
    v: float,
    dt: float,
    x0: np.ndarray,
    n_steps: int,
    policy: Callable[[np.ndarray], float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """선형 Whipple 모델을 ZOH로 정확히 굴린다. policy가 None이면 T_δ = 0 (손 놓고 주행).

    Returns:
        xs: (n_steps + 1, 4), us: (n_steps,)
    """
    Ad, Bd = discrete_state_space(mats, v, dt)
    b = Bd[:, STEER]
    xs = np.zeros((n_steps + 1, 4))
    us = np.zeros(n_steps)
    xs[0] = x0
    for k in range(n_steps):
        us[k] = 0.0 if policy is None else float(policy(xs[k]))
        xs[k + 1] = Ad @ xs[k] + b * us[k]
    return xs, us
