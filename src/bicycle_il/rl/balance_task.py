"""2-1 과제(직선 균형 + 목표 속도 유지)의 행동 변환, 관측, 보상, 종료, 초기 상태 분포.

엔진과 무관한 torch 함수다. Isaac Lab 환경은 물리 상태를 읽어 이 함수들을 부르고, Mac에서는 MuJoCo로 같은 함수를 확인한다.
설정은 configs/stage2/balance_task.yaml (사람이 읽기 쉽게 deg 단위) → BalanceTask.from_config가 SI 단위로 바꾼다.

텐서 (N = env 수, dtype·device는 입력을 따른다)
    x          (N, 4)  [φ, δ, φ̇, δ̇]  Meijaard 규약: φ > 0 오른쪽으로 기움, δ > 0 오른쪽 조향 [rad, rad/s]
    v          (N,)    진행 방향 속도 [m/s]
    v_target   (N,)    목표 속도 v* [m/s]
    action     (N, 2)  정책 출력 [a_steer, a_speed]. 범위 밖 값은 [−1, 1]로 자른다
    obs        (N, 8)  [φ, δ, φ̇, δ̇, v, v*, a_prev_steer, a_prev_speed]. 상태는 scale로 나누고, v·v*는 중심·반폭으로 정규화

조향 행동 방식
    steer_angle   δ* = a_steer · steer_angle_max. 환경이 관절 PD(토크 한계 steer_torque_max)로 따라가게 한다
    steer_torque  T_δ = a_steer · steer_torque_max를 조향 관절에 직접 건다
    a_steer = 0의 뜻이 다르다: 조향각 모드는 "곧게 붙잡기"(자기안정 없음), 토크 모드는 "손 놓기"(자유 조향).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

ACTION_DIM = 2
OBS_DIM = 8
MODES = ("steer_angle", "steer_torque")


@dataclass(frozen=True)
class BalanceTask:
    speed_range: tuple[float, float]  # [m/s]
    mode: str
    steer_angle_max: float  # [rad]
    steer_torque_max: float  # [N·m]
    speed_residual_max: float  # [m/s]
    obs_scale: tuple[float, float, float, float]  # φ, δ, φ̇, δ̇ [rad, rad, rad/s, rad/s]
    speed_center: float  # [m/s]
    speed_half_range: float  # [m/s]
    w_alive: float
    w_speed: float
    speed_sigma: float  # [m/s]
    w_phidot_sq: float
    w_action_rate_sq: float
    w_terminated: float
    fail_phi: float  # [rad]
    fail_delta: float  # [rad]
    episode_length_s: float
    reset_phi0: float  # [rad]
    reset_phidot0: float  # [rad/s]

    @classmethod
    def from_config(cls, cfg: dict) -> "BalanceTask":
        r = np.deg2rad
        a, s, w, t, z = cfg["action"], cfg["observation_scale"], cfg["reward"], cfg["termination"], cfg["reset"]
        if a["mode"] not in MODES:
            raise ValueError(f"action.mode는 {MODES} 중 하나: {a['mode']}")
        return cls(
            speed_range=tuple(cfg["speed_range_m_s"]), mode=a["mode"], steer_angle_max=r(a["steer_angle_max_deg"]),
            steer_torque_max=a["steer_torque_max_nm"], speed_residual_max=a["speed_residual_max_m_s"],
            obs_scale=(r(s["phi_deg"]), r(s["delta_deg"]), r(s["phidot_deg_s"]), r(s["deltadot_deg_s"])),
            speed_center=s["speed_center_m_s"], speed_half_range=s["speed_half_range_m_s"],
            w_alive=w["alive"], w_speed=w["speed"], speed_sigma=w["speed_sigma_m_s"], w_phidot_sq=w["phidot_sq"],
            w_action_rate_sq=w["action_rate_sq"], w_terminated=w["terminated"],
            fail_phi=r(t["phi_deg"]), fail_delta=r(t["delta_deg"]), episode_length_s=cfg["episode_length_s"],
            reset_phi0=r(z["phi0_deg"]), reset_phidot0=r(z["phidot0_deg_s"]),
        )

    # ------------------------------------------------------------ 행동
    def command(self, action: torch.Tensor, v_target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """정책 출력 → (조향 명령 (N,), 뒷바퀴 진행 속도 명령 (N,) [m/s]).

        조향 명령은 모드에 따라 δ* [rad] 또는 T_δ [N·m]다. 뒷바퀴 각속도 목표는 속도 명령 / 뒷바퀴 반지름.
        """
        a = action.clamp(-1.0, 1.0)
        steer = a[:, 0] * (self.steer_angle_max if self.mode == "steer_angle" else self.steer_torque_max)
        speed = v_target + a[:, 1] * self.speed_residual_max
        return steer, speed

    # ------------------------------------------------------------ 관측
    def observe(self, x: torch.Tensor, v: torch.Tensor, v_target: torch.Tensor,
                prev_action: torch.Tensor) -> torch.Tensor:
        """→ (N, OBS_DIM). 참 상태를 그대로 보는 teacher 관측 (노이즈 없음)."""
        scale = x.new_tensor(self.obs_scale)
        sp = lambda u: (u - self.speed_center) / self.speed_half_range  # noqa: E731
        return torch.cat([x / scale, sp(v)[:, None], sp(v_target)[:, None], prev_action.clamp(-1.0, 1.0)], dim=-1)

    # ------------------------------------------------------------ 보상·종료
    def terminated(self, x: torch.Tensor) -> torch.Tensor:
        """넘어짐(|φ| > fail_phi) 또는 핸들 돌아감(|δ| > fail_delta) → (N,) bool"""
        return (x[:, 0].abs() > self.fail_phi) | (x[:, 1].abs() > self.fail_delta)

    def reward(self, x: torch.Tensor, v: torch.Tensor, v_target: torch.Tensor, action: torch.Tensor,
               prev_action: torch.Tensor, terminated: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """→ (합 (N,), 항별 값 dict). 항별 값은 가중치를 곱한 뒤의 값이라 합과 바로 비교된다."""
        da = action.clamp(-1.0, 1.0) - prev_action.clamp(-1.0, 1.0)
        terms = {
            "alive": torch.full_like(v, self.w_alive),
            "speed": self.w_speed * torch.exp(-(((v - v_target) / self.speed_sigma) ** 2)),
            "phidot_sq": self.w_phidot_sq * x[:, 2] ** 2,
            "action_rate_sq": self.w_action_rate_sq * torch.sum(da**2, dim=-1),
            "terminated": self.w_terminated * terminated.to(v.dtype),
        }
        return sum(terms.values()), terms

    # ------------------------------------------------------------ 초기 상태
    def sample_reset(self, n: int, generator: torch.Generator | None = None,
                     device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """새 에피소드의 목표 속도와 초기 섭동. 직진 v*에서 출발한다(초기 속도 = v*).

        Returns: v_target (n,) U[speed_range], phi0 (n,) U[±reset_phi0], phidot0 (n,) U[±reset_phidot0]
        """
        u = torch.rand(3, n, generator=generator, device=device)
        lo, hi = self.speed_range
        return {"v_target": lo + (hi - lo) * u[0], "phi0": self.reset_phi0 * (2 * u[1] - 1),
                "phidot0": self.reset_phidot0 * (2 * u[2] - 1)}
