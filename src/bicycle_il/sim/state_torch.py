"""bicycle_il.sim.state의 torch 버전. Isaac Lab 환경에서 env 전체를 GPU 배치로 계산할 때 쓴다.

식과 규약은 numpy 버전(bicycle_il.sim.state)과 같다. 테스트가 두 버전의 값이 같은지 확인한다.

    좌표: asset z-up (x 전방, y 왼쪽, z 위). 쿼터니언은 (x, y, z, w) 순서(Isaac Lab 3.0, Newton 규약).
    뒷 차체 자세 R = Rz(ψ) Rx(φ) Ry(θ):  φ = asin(R[2, 1]),  ψ = atan2(−R[0, 1], R[1, 1])
    φ̇ = ω_world · e_heading,  e_heading = (cos ψ, sin ψ, 0)

입력 shape: quat_xyzw (N, 4), omega_world·lin_vel_world (N, 3), steer·steer_rate (N,).
dtype과 device는 입력을 따른다 (Isaac Lab은 float32, cuda).
"""

from __future__ import annotations

import torch


def quat_xyzw_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) xyzw → (..., 3, 3). 정규화하지 않은 입력도 받는다."""
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=-1)
    return R.reshape(*q.shape[:-1], 3, 3)


def _heading(R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(ψ (N,), e_heading (N, 3))"""
    psi = torch.atan2(-R[..., 0, 1], R[..., 1, 1])
    e = torch.stack([torch.cos(psi), torch.sin(psi), torch.zeros_like(psi)], dim=-1)
    return psi, e


def yaw(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """진행 방향 각 ψ (N,) [rad]. 월드 x축 기준, 왼쪽(+y)으로 돌면 양수."""
    return _heading(quat_xyzw_to_matrix(quat_xyzw))[0]


def meijaard_state(quat_xyzw: torch.Tensor, omega_world: torch.Tensor, steer: torch.Tensor,
                   steer_rate: torch.Tensor) -> torch.Tensor:
    """→ (N, 4) [φ, δ, φ̇, δ̇] [rad, rad, rad/s, rad/s]"""
    R = quat_xyzw_to_matrix(quat_xyzw)
    phi = torch.asin(torch.clamp(R[..., 2, 1], -1.0, 1.0))
    _, e = _heading(R)
    phidot = torch.sum(omega_world * e, dim=-1)
    return torch.stack([phi, steer, phidot, steer_rate], dim=-1)


def heading_speed(quat_xyzw: torch.Tensor, lin_vel_world: torch.Tensor) -> torch.Tensor:
    """진행 방향 속도 (N,) [m/s]"""
    _, e = _heading(quat_xyzw_to_matrix(quat_xyzw))
    return torch.sum(lin_vel_world * e, dim=-1)


def initial_root_state(rear_hub: torch.Tensor, rear_frame_com: torch.Tensor, v: torch.Tensor, phi0: torch.Tensor,
                       phidot0: torch.Tensor) -> dict[str, torch.Tensor]:
    """직진 v에 기울기 φ0와 roll 각속도 φ̇0를 준 초기 상태. numpy 버전(bicycle_il.sim.state.initial_root_state)과 같은 식.

    자전거 전체를 지면 x축(두 바퀴 접지점을 잇는 선) 기준으로 φ0만큼 돌리고 같은 축 기준으로 φ̇0로 돌게 한다.
    rear_hub, rear_frame_com: (3,) 또는 (n, 3) 기준 자세의 뒷 차체 원점(뒷바퀴 중심)과 질량중심 [m]
        (짐을 실으면 env마다 질량중심이 다르다, 실험 1 DR). v, phi0, phidot0: (n,)
    Returns: pos (n, 3), quat_xyzw (n, 4), lin_vel_origin (n, 3), lin_vel_com (n, 3), ang_vel (n, 3). 월드 좌표, env 원점 기준
    """
    c, s = torch.cos(phi0), torch.sin(phi0)
    zero = torch.zeros_like(phi0)

    def rot_x(p: torch.Tensor) -> torch.Tensor:  # Rx(φ0) @ p, p: (3,) 또는 (n, 3) → (n, 3)
        p = p.expand(phi0.shape[0], 3)
        return torch.stack([p[:, 0], c * p[:, 1] - s * p[:, 2], s * p[:, 1] + c * p[:, 2]], dim=-1)

    def spin(p: torch.Tensor) -> torch.Tensor:  # (φ̇0, 0, 0) × p
        return torch.stack([zero, -phidot0 * p[:, 2], phidot0 * p[:, 1]], dim=-1)

    pos, com = rot_x(rear_hub), rot_x(rear_frame_com)
    fwd = torch.stack([v, zero, zero], dim=-1)
    return {
        "pos": pos,
        "quat_xyzw": torch.stack([torch.sin(phi0 / 2), zero, zero, torch.cos(phi0 / 2)], dim=-1),
        "lin_vel_origin": fwd + spin(pos),
        "lin_vel_com": fwd + spin(com),
        "ang_vel": torch.stack([phidot0, zero, zero], dim=-1),
    }


def rear_contact_xy(hub_xy: torch.Tensor, psi: torch.Tensor, phi: torch.Tensor, r: float) -> torch.Tensor:
    """numpy 버전(bicycle_il.sim.state.rear_contact_xy)과 같은 식. (N, 2) [m]."""
    k = r * torch.sin(phi)
    return hub_xy + torch.stack([-k * torch.sin(psi), k * torch.cos(psi)], dim=-1)
