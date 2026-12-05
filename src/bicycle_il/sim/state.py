"""물리 엔진의 뒷 차체 자세·각속도와 조향 관절에서 Meijaard 상태 [φ, δ, φ̇, δ̇]를 계산한다 (엔진 공통, numpy).

좌표: asset z-up (x 전방, y 왼쪽, z 위). 쿼터니언은 (x, y, z, w) 순서다(Isaac Lab 3.0, Newton 규약).
MuJoCo는 (w, x, y, z)라서 넘기기 전에 바꾼다.

    뒷 차체 자세 R = Rz(ψ) Rx(φ) Ry(θ)  (yaw → roll → pitch, Meijaard와 같은 순서)
        φ = asin(R[2, 1]),   ψ = atan2(−R[0, 1], R[1, 1])
    φ̇ = ω_world · e_heading,  e_heading = (cos ψ, sin ψ, 0)
        ZXY 분해에서 ω = ψ̇ e_z + φ̇ e_x' + θ̇ e_y''이고 e_x' ⟂ e_z, e_x' ⟂ e_y''라서 정확한 식이다.
    δ, δ̇ = 조향 관절 위치·속도 (asset이 δ > 0 = 오른쪽 조향이 되도록 축을 잡음)
"""

from __future__ import annotations

import numpy as np


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    """(..., 4) xyzw → (..., 3, 3). 정규화하지 않은 입력도 받는다."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=-1)
    return R.reshape(*q.shape[:-1], 3, 3)


def meijaard_state(quat_xyzw: np.ndarray, omega_world: np.ndarray, steer: np.ndarray,
                   steer_rate: np.ndarray) -> np.ndarray:
    """뒷 차체 쿼터니언 (N, 4) xyzw, 월드 각속도 (N, 3), 조향각·조향 속도 (N,) → (N, 4) [φ, δ, φ̇, δ̇]"""
    R = quat_xyzw_to_matrix(quat_xyzw)
    phi = np.arcsin(np.clip(R[..., 2, 1], -1.0, 1.0))
    psi = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    heading = np.stack([np.cos(psi), np.sin(psi), np.zeros_like(psi)], axis=-1)
    phidot = np.sum(np.asarray(omega_world) * heading, axis=-1)
    return np.stack([phi, np.asarray(steer, float), phidot, np.asarray(steer_rate, float)], axis=-1)


def heading_speed(quat_xyzw: np.ndarray, lin_vel_world: np.ndarray) -> np.ndarray:
    """진행 방향 속도 (N,). lin_vel_world: (N, 3) [m/s]"""
    R = quat_xyzw_to_matrix(quat_xyzw)
    psi = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    heading = np.stack([np.cos(psi), np.sin(psi), np.zeros_like(psi)], axis=-1)
    return np.sum(np.asarray(lin_vel_world) * heading, axis=-1)


def initial_root_state(rear_hub: np.ndarray, rear_frame_com: np.ndarray, v: np.ndarray, phi0: np.ndarray,
                       phidot0: np.ndarray) -> dict[str, np.ndarray]:
    """직진 v에 기울기 φ0와 roll 각속도 φ̇0를 준 초기 상태 (엔진 공통, z-up 월드, 원점 = 뒷바퀴 접지점).

    자전거 전체를 지면의 x축(두 바퀴 접지점을 잇는 선) 기준으로 φ0만큼 돌리고, 같은 축 기준으로 φ̇0로 돌게 한다.
    그래서 접지점의 초기 속도가 접촉과 맞는다. 조향은 0, 관절 좌표는 기준 자세 그대로다.

    rear_hub, rear_frame_com: (3,) 기준 자세의 뒷 차체 원점(뒷바퀴 중심)과 뒷 차체 질량중심 [m]
    v, phi0, phidot0: (N,) [m/s, rad, rad/s]
    Returns (모두 월드 좌표, N행):
        pos (N, 3)          뒷 차체 원점 위치
        quat_xyzw (N, 4)    뒷 차체 자세
        lin_vel_origin (N, 3)  원점 선속도 (MuJoCo freejoint qvel 규약)
        lin_vel_com (N, 3)     질량중심 선속도 (Isaac Lab write_root_velocity 규약)
        ang_vel (N, 3)
    """
    v, phi0, phidot0 = (np.atleast_1d(np.asarray(a, float)) for a in (v, phi0, phidot0))
    c, s = np.cos(phi0), np.sin(phi0)
    zero, one = np.zeros_like(phi0), np.ones_like(phi0)
    Rx = np.stack([np.stack([one, zero, zero], -1), np.stack([zero, c, -s], -1), np.stack([zero, s, c], -1)], -2)
    pos = Rx @ np.asarray(rear_hub, float)
    com = Rx @ np.asarray(rear_frame_com, float)
    omega = np.stack([phidot0, zero, zero], -1)
    fwd = np.stack([v, zero, zero], -1)
    return {
        "pos": pos,
        "quat_xyzw": np.stack([np.sin(phi0 / 2), zero, zero, np.cos(phi0 / 2)], -1),
        "lin_vel_origin": fwd + np.cross(omega, pos),
        "lin_vel_com": fwd + np.cross(omega, com),
        "ang_vel": omega,
    }


def rear_contact_xy(hub_xy: np.ndarray, psi: np.ndarray, phi: np.ndarray, r: float) -> np.ndarray:
    """뒷바퀴 중심(뒷 차체 원점) 평면 위치 → 뒷바퀴 접지점 평면 위치 (N, 2) [m]. 칼날 바퀴, pitch 0 가정.

    오른쪽으로 φ만큼 기울면 중심이 접지점보다 오른쪽으로 r·sin φ 가 있다. 오른쪽 단위벡터 = (sin ψ, −cos ψ).
    hub_xy (N, 2), psi·phi (N,) [rad]. 경로 추종 오차는 이 점(Meijaard 운동학의 뒷바퀴 접지점)으로 잰다.
    """
    k = r * np.sin(phi)
    return hub_xy + np.stack([-k * np.sin(psi), k * np.cos(psi)], axis=-1)
