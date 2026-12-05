"""2-2 모델 기반 기준선: 경로 추종 LQR(선형 Whipple + 진행 방향·횡오차) + 곡률 기반 속도 규칙.

"사람이 설계한 제어기"다. RL이 스스로 고른 속도·조향과 비교하는 데 쓴다(제안서 실험 1).

상태 z = [φ, δ, φ̇, δ̇, e_ψ, e_y]  (φ, δ: Meijaard 규약. e_ψ, e_y: bicycle_il.rl.path 규약, 왼쪽 +)
    ż[:4] = A(v) z[:4] + B(v) T_δ                  선형 Whipple (Meijaard 2007)
    ė_ψ = −(v δ + c δ̇) cos λ / w − v κ            뒷바퀴 접지점 운동학. 오른쪽 조향 δ > 0이면 오른쪽(ψ −)으로 돈다
    ė_y = v e_ψ                                     작은 각 근사
    (MuJoCo 3D 자전거에서 yaw rate 식이 상대 RMS 1.2–1.8% 안에서 맞음, 2026-11-22. 원문 대조는 기억 기반)
입력 u = T_δ [N·m] (조향 토크 모드).

정상 선회 앞먹임 (곡률 κ, 속도 v, δ̇ = φ̇ = 0):
    ψ̇ = v κ  →  δ_ss = −w κ / cos λ
    (g K0 + v² K2) [φ, δ]ᵀ = [0, T]ᵀ  →  φ_ss = −Kv[0,1] δ_ss / Kv[0,0],  T_ss = Kv[1,0] φ_ss + Kv[1,1] δ_ss
제어: T_δ = T_ss − K(v) (z − z_ss),  z_ss = [φ_ss, δ_ss, 0, 0, 0, 0]. κ는 앞쪽 preview 지점에서 읽는다.
    LQR이 φ를 목표 기울기로 옮기려면 먼저 반대로 조향해야 한다(역조향). 이 제어기는 역조향을 따로 넣지 않는다.

속도 규칙: v_cmd = min(v_max, min_{앞쪽 창} √(g tan φ_lim / |κ|))  (정상 선회 점질량 근사, path.lean_limited_speed)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bicycle_il.dynamics.whipple import BenchmarkParams, WhippleMatrices, discretize_zoh, state_space
from bicycle_il.experts.lqr import GainSchedule, dlqr

STEER = 1  # state_space B의 조향 토크 열


@dataclass(frozen=True)
class PathLqrWeights:
    """Bryson 허용 최대값 [rad, rad/s, m, N·m]."""

    phi: float
    delta: float
    phi_dot: float
    delta_dot: float
    e_psi: float
    e_y: float
    torque: float

    @classmethod
    def from_config(cls, w: dict) -> "PathLqrWeights":
        r = math.radians
        return cls(r(w["phi_max_deg"]), r(w["delta_max_deg"]), r(w["phi_dot_max_deg_s"]), r(w["delta_dot_max_deg_s"]),
                   r(w["e_psi_max_deg"]), w["e_y_max_m"], w["torque_max_nm"])

    def Q(self) -> np.ndarray:
        return np.diag(1.0 / np.array([self.phi, self.delta, self.phi_dot, self.delta_dot, self.e_psi, self.e_y]) ** 2)

    def R(self) -> np.ndarray:
        return np.array([[1.0 / self.torque**2]])


def path_state_space(mats: WhippleMatrices, p: BenchmarkParams, v: float) -> tuple[np.ndarray, np.ndarray]:
    """→ A (6, 6), B (6, 1). 곡률 κ는 외란이라 넣지 않는다(앞먹임으로 따로 처리)."""
    A4, B4 = state_space(mats, v)
    A = np.zeros((6, 6))
    A[:4, :4] = A4
    A[4, 1] = -v * math.cos(p.lam) / p.w
    A[4, 3] = -p.c * math.cos(p.lam) / p.w
    A[5, 4] = v
    B = np.zeros((6, 1))
    B[:4, 0] = B4[:, STEER]
    return A, B


def steady_turn(mats: WhippleMatrices, p: BenchmarkParams, v: float, kappa: np.ndarray | float):
    """곡률 κ (왼쪽 +) [1/m]의 정상 선회 → (φ_ss, δ_ss, T_ss). κ와 같은 shape. 왼쪽 선회면 φ, δ < 0."""
    kappa = np.asarray(kappa, dtype=float)
    Kv = mats.g * mats.K0 + v**2 * mats.K2 + mats.K_ext
    delta = -p.w * kappa / math.cos(p.lam)
    phi = -Kv[0, 1] * delta / Kv[0, 0]
    torque = Kv[1, 0] * phi + Kv[1, 1] * delta
    return phi, delta, torque


def build_path_gain_schedule(mats: WhippleMatrices, p: BenchmarkParams, v_grid: np.ndarray, dt: float,
                             weights: PathLqrWeights, torque_limit: float | None = None) -> GainSchedule:
    """속도별 6상태 이산 LQR gain 표. GainSchedule.K는 (n_v, 6)."""
    Q, R = weights.Q(), weights.R()
    K = np.zeros((len(v_grid), 6))
    for i, v in enumerate(v_grid):
        Ad, Bd = discretize_zoh(*path_state_space(mats, p, v), dt)
        K[i] = dlqr(Ad, Bd, Q, R)[0][0]
    return GainSchedule(v_grid=np.asarray(v_grid, dtype=float), K=K, dt=dt, torque_limit=torque_limit)


@dataclass
class PathLqrController:
    """경로 추종 LQR + 정상 선회 앞먹임 + 곡률 속도 규칙 (자전거 1대, numpy)."""

    mats: WhippleMatrices
    params: BenchmarkParams
    schedule: GainSchedule
    torque_limit: float
    phi_limit: float  # [rad] 속도 규칙의 정상 선회 기울기 한계
    speed_window_s: float  # [s] 속도 규칙이 앞을 보는 시간
    kappa_preview_s: float  # [s] 앞먹임 곡률을 읽는 앞 시간

    def speed_command(self, kappa_ahead: np.ndarray, v_max: float, g: float = 9.81) -> float:
        """앞쪽 창의 곡률들 (K,) → v_cmd = min(v_max, min √(g tan φ_lim / |κ|))."""
        k = float(np.max(np.abs(kappa_ahead))) if len(kappa_ahead) else 0.0
        return v_max if k < 1e-9 else min(v_max, math.sqrt(g * math.tan(self.phi_limit) / k))

    def steer_torque(self, x: np.ndarray, e_psi: float, e_y: float, v: float, kappa: float) -> float:
        """T_δ = T_ss − K(v)(z − z_ss). x = [φ, δ, φ̇, δ̇]."""
        vg = float(np.clip(v, self.schedule.v_grid[0], self.schedule.v_grid[-1]))
        phi_ss, delta_ss, t_ss = steady_turn(self.mats, self.params, vg, kappa)
        z = np.array([x[0] - phi_ss, x[1] - delta_ss, x[2], x[3], e_psi, e_y])
        u = float(t_ss) - float(self.schedule.gain(vg) @ z)
        return float(np.clip(u, -self.torque_limit, self.torque_limit))


def make_path_controller(ctrl: PathLqrController, task, paths):
    """PathLqrController → mujoco_rollout.path_rollout의 controller(obs, info) → action (조향 토크 모드 PathTask).

    앞먹임 곡률은 v × kappa_preview_s 앞, 속도 규칙은 v × speed_window_s 앞까지의 곡률을 본다.
    """
    import torch

    from bicycle_il.rl import path as PT

    lo, hi = task.speed_cmd_range

    def f(obs, info):
        v, s = max(info["v"], 0.1), info["s"]
        ahead = torch.tensor([[s + v * ctrl.kappa_preview_s]], dtype=torch.float64)
        kap = float(PT.kappa_at(paths, ahead)[0, 0])
        window = torch.linspace(s, s + v * ctrl.speed_window_s, 25, dtype=torch.float64)[None]
        v_cmd = ctrl.speed_command(PT.kappa_at(paths, window)[0].numpy(), info["v_max"])
        torque = ctrl.steer_torque(info["x"], info["e_psi"], info["e_y"], v, kap)
        return np.array([torque / task.steer_torque_max, 2 * (v_cmd - lo) / (hi - lo) - 1])

    return f
