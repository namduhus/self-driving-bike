"""2-2 과제(경로 추종, 속도는 정책이 정함)의 행동 변환, 구동 한계, 관측, 보상, 종료, 초기 상태 분포.

엔진과 무관한 torch 함수다. Isaac Lab 환경과 Mac의 MuJoCo 확인이 같은 함수를 쓴다(2-1 BalanceTask와 같은 구조).
경로 기하(생성, 투영, waypoint)는 bicycle_il.rl.path에 있다. 설정은 configs/stage2/path_task.yaml.

정책 step 한 번 (control_dt = 20 ms)
    1. command(a)            a → 조향 명령, 속도 명령 v_cmd ∈ speed_cmd_range
    2. drive_step(v_ref, ..) 구동 목표 속도 v_ref를 v_cmd 쪽으로 구동 한계만큼만 옮긴다 → 뒷바퀴 속도 actuator 목표
    3. 물리 진행
    4. path.project → s, e_y, e_ψ. progress = (s − s_prev) / control_dt
    5. terminated / reward / observe

텐서 (N = env 수, dtype·device는 입력을 따른다)
    x (N, 4) [φ, δ, φ̇, δ̇] Meijaard 규약 [rad, rad/s]
    v, v_max, v_ref, progress (N,) [m/s]. e_y (N,) [m, 왼쪽 +], e_psi (N,) [rad, 왼쪽을 보면 +]
    waypoints (N, K, 2) 자전거 기준 [앞, 왼쪽] [m]
    action (N, 2) [a_steer, a_speed] ∈ [−1, 1]
    obs (N, OBS_DIM) = [x/scale (4), v, v_max, v_ref (3, 정규화), e_y, e_ψ (2), waypoints (2K), a_prev (2)]

5단계 추가 (설정에 있을 때만, 없으면 2–3단계와 같음)
    action.speed_cmd_floor_m_s: 속도 명령의 아래 끝 (그 아래는 보조 바퀴 정지 모드가 맡음). command()에서 자른다
    reset.start: {fraction, speed_m_s, phi0_deg, phidot0_deg_s} 그 비율의 에피소드는 느린 속도로 거의 똑바로 서서 출발
        (보조 바퀴를 올린 직후). v0 ~ U[speed_m_s] (v_max 이하), φ0·φ̇0 ~ U[±]
    조향 모터(bicycle_il.rl.steer_motor)와 에피소드 중 v_max 변화(bicycle_il.rl.vmax_events)는 각 모듈이 맡는다

구동 한계 (뒷바퀴 허브 모터)
    가속: v_ref는 a_up(v)·dt까지만 오른다. a_up(v) = min(T_max / (r·m), P / (m·max(v, v_min)))
    감속: v_ref는 a_brake·dt까지만 내려간다.
    뒷바퀴 속도 actuator(감쇠 200 N·m·s/rad)는 v_ref를 바로 따라가므로, 한계는 v_ref의 변화율로 건다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from bicycle_il.rl.balance_task import MODES

ACTION_DIM = 2


@dataclass(frozen=True)
class PathTask:
    mode: str
    steer_angle_max: float  # [rad]
    steer_torque_max: float  # [N·m]
    speed_cmd_range: tuple[float, float]  # [m/s]
    speed_max_range: tuple[float, float]  # [m/s] 에피소드마다 뽑는 v_max 범위
    power: float  # [W]
    wheel_torque_max: float  # [N·m]
    brake_decel: float  # [m/s²]
    min_speed_for_power: float  # [m/s]
    mass: float  # [kg] 자전거 전체 질량 (구동 한계용)
    wheel_radius: float  # [m] 뒷바퀴 반지름
    obs_scale: tuple[float, float, float, float]  # φ, δ, φ̇, δ̇
    speed_center: float
    speed_half_range: float
    e_y_scale: float  # [m]
    e_psi_scale: float  # [rad]
    waypoint_scale: float  # [m]
    waypoint_spacing: float  # [m]
    waypoint_count: int
    w_progress: float
    w_overspeed_sq: float
    w_e_y_sq: float
    w_e_psi_sq: float
    w_phidot_sq: float
    w_action_rate_sq: float
    w_terminated: float
    fail_phi: float  # [rad]
    fail_delta: float  # [rad]
    fail_e_y: float  # [m]
    episode_length_s: float
    speed0_min: float  # [m/s]
    reset_phi0: float  # [rad]
    reset_phidot0: float  # [rad/s]
    speed_cmd_floor: float | None = None  # [m/s] 5단계: 속도 명령 아래 끝
    start_fraction: float = 0.0  # 5단계: 느린 출발 에피소드 비율
    start_speed: tuple[float, float] = (1.5, 2.0)  # [m/s]
    start_phi0: float = 0.0  # [rad]
    start_phidot0: float = 0.0  # [rad/s]

    @classmethod
    def from_config(cls, cfg: dict, mass: float, wheel_radius: float) -> "PathTask":
        """mass [kg], wheel_radius [m]는 자전거 설정에서 넣는다(물리 값이라 과제 설정에 두 번 적지 않는다)."""
        r = np.deg2rad
        a, d, s, w, t, z = (cfg[k] for k in ("action", "drive", "observation_scale", "reward", "termination", "reset"))
        if a["mode"] not in MODES:
            raise ValueError(f"action.mode는 {MODES} 중 하나: {a['mode']}")
        return cls(
            mode=a["mode"], steer_angle_max=r(a["steer_angle_max_deg"]), steer_torque_max=a["steer_torque_max_nm"],
            speed_cmd_range=tuple(a["speed_cmd_range_m_s"]), speed_max_range=tuple(cfg["speed_max_range_m_s"]),
            power=d["power_w"], wheel_torque_max=d["wheel_torque_max_nm"], brake_decel=d["brake_decel_m_s2"],
            min_speed_for_power=d["min_speed_for_power_m_s"], mass=float(mass), wheel_radius=float(wheel_radius),
            obs_scale=(r(s["phi_deg"]), r(s["delta_deg"]), r(s["phidot_deg_s"]), r(s["deltadot_deg_s"])),
            speed_center=s["speed_center_m_s"], speed_half_range=s["speed_half_range_m_s"], e_y_scale=s["e_y_m"],
            e_psi_scale=r(s["e_psi_deg"]), waypoint_scale=s["waypoint_m"],
            waypoint_spacing=cfg["waypoints"]["spacing_m"], waypoint_count=int(cfg["waypoints"]["count"]),
            w_progress=w["progress"], w_overspeed_sq=w["overspeed_sq"], w_e_y_sq=w["e_y_sq"], w_e_psi_sq=w["e_psi_sq"],
            w_phidot_sq=w["phidot_sq"], w_action_rate_sq=w["action_rate_sq"], w_terminated=w["terminated"],
            fail_phi=r(t["phi_deg"]), fail_delta=r(t["delta_deg"]), fail_e_y=t["e_y_m"],
            episode_length_s=cfg["episode_length_s"], speed0_min=z["speed0_min_m_s"],
            reset_phi0=r(z["phi0_deg"]), reset_phidot0=r(z["phidot0_deg_s"]),
            speed_cmd_floor=a.get("speed_cmd_floor_m_s"),
            start_fraction=float((z.get("start") or {}).get("fraction", 0.0)),
            start_speed=tuple((z.get("start") or {}).get("speed_m_s", (1.5, 2.0))),
            start_phi0=r((z.get("start") or {}).get("phi0_deg", 0.0)),
            start_phidot0=r((z.get("start") or {}).get("phidot0_deg_s", 0.0)),
        )

    @property
    def obs_dim(self) -> int:
        return 4 + 3 + 2 + 2 * self.waypoint_count + ACTION_DIM

    # ------------------------------------------------------------ 행동·구동
    def command(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """→ (조향 명령 (N,) δ* [rad] 또는 T_δ [N·m], 속도 명령 v_cmd (N,) [m/s])."""
        a = action.clamp(-1.0, 1.0)
        steer = a[:, 0] * (self.steer_angle_max if self.mode == "steer_angle" else self.steer_torque_max)
        lo, hi = self.speed_cmd_range
        v_cmd = lo + (hi - lo) * 0.5 * (a[:, 1] + 1.0)
        if self.speed_cmd_floor is not None:
            v_cmd = v_cmd.clamp(min=self.speed_cmd_floor)
        return steer, v_cmd

    def accel_limit(self, v: torch.Tensor, mass: torch.Tensor | float | None = None) -> torch.Tensor:
        """가속 한계 a_up(v) = min(T_max / (r·m), P / (m·max(v, v_min))) [m/s²].

        mass: 짐을 실은 env별 질량 (N,) [kg] (실험 1 DR). None이면 자전거 질량 self.mass.
        """
        m = self.mass if mass is None else mass
        torque_lim = self.wheel_torque_max / (self.wheel_radius * m)
        power_lim = self.power / (m * v.clamp(min=self.min_speed_for_power))
        return torch.minimum(power_lim, torch.as_tensor(torque_lim, dtype=v.dtype, device=v.device))

    def drive_step(self, v_ref: torch.Tensor, v_cmd: torch.Tensor, v: torch.Tensor, dt: float,
                   mass: torch.Tensor | float | None = None) -> torch.Tensor:
        """구동 목표 속도 v_ref를 v_cmd 쪽으로 한계만큼만 옮긴다 → 새 v_ref (N,) [m/s]. mass는 accel_limit 참고."""
        up = v_ref + self.accel_limit(v, mass) * dt
        down = v_ref - self.brake_decel * dt
        return torch.minimum(torch.maximum(v_cmd, down), up)

    # ------------------------------------------------------------ 관측
    def _sp(self, u: torch.Tensor) -> torch.Tensor:
        return (u - self.speed_center) / self.speed_half_range

    def observe(self, x: torch.Tensor, v: torch.Tensor, v_max: torch.Tensor, v_ref: torch.Tensor, e_y: torch.Tensor,
                e_psi: torch.Tensor, waypoints: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        """→ (N, obs_dim). 참 상태를 그대로 보는 teacher 관측 (노이즈 없음)."""
        scale = x.new_tensor(self.obs_scale)
        n = x.shape[0]
        return torch.cat([
            x / scale, self._sp(v)[:, None], self._sp(v_max)[:, None], self._sp(v_ref)[:, None],
            (e_y / self.e_y_scale)[:, None], (e_psi / self.e_psi_scale)[:, None],
            (waypoints / self.waypoint_scale).reshape(n, -1), prev_action.clamp(-1.0, 1.0)], dim=-1)

    # ------------------------------------------------------------ 보상·종료
    def terminated(self, x: torch.Tensor, e_y: torch.Tensor) -> torch.Tensor:
        """넘어짐(|φ|), 핸들 돌아감(|δ|), 경로 이탈(|e_y|) → (N,) bool"""
        return (x[:, 0].abs() > self.fail_phi) | (x[:, 1].abs() > self.fail_delta) | (e_y.abs() > self.fail_e_y)

    def reward(self, x: torch.Tensor, v: torch.Tensor, v_max: torch.Tensor, progress: torch.Tensor, e_y: torch.Tensor,
               e_psi: torch.Tensor, action: torch.Tensor, prev_action: torch.Tensor,
               terminated: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """→ (합 (N,), 항별 값 dict, 가중치를 곱한 뒤).

        progress = 경로 위 진행 속도 ṡ [m/s]. v_max까지만 인정하고 v_max로 나눈다 → v_max로 달리면 step마다 w_progress.
        뒤로 가면 음수(−1까지)다.
        """
        da = action.clamp(-1.0, 1.0) - prev_action.clamp(-1.0, 1.0)
        prog = torch.minimum(progress, v_max).clamp(min=-v_max) / v_max
        terms = {
            "progress": self.w_progress * prog,
            "overspeed_sq": self.w_overspeed_sq * (v - v_max).clamp(min=0.0) ** 2,
            "e_y_sq": self.w_e_y_sq * e_y**2,
            "e_psi_sq": self.w_e_psi_sq * e_psi**2,
            "phidot_sq": self.w_phidot_sq * x[:, 2] ** 2,
            "action_rate_sq": self.w_action_rate_sq * torch.sum(da**2, dim=-1),
            "terminated": self.w_terminated * terminated.to(v.dtype),
        }
        return sum(terms.values()), terms

    # ------------------------------------------------------------ 초기 상태
    def sample_reset(self, n: int, generator: torch.Generator | None = None,
                     device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """새 에피소드: v_max ~ U[speed_max_range], v0 ~ U[min(speed0_min, v_max), v_max], φ0, φ̇0 ~ U[±].

        경로 시작점에서 경로 방향(+x)으로 출발한다. 경로는 bicycle_il.rl.path.generate로 따로 뽑는다.
        """
        u = torch.rand(4, n, generator=generator, device=device)
        lo, hi = self.speed_max_range
        v_max = lo + (hi - lo) * u[0]
        v_lo = torch.clamp(v_max, max=self.speed0_min)
        out = {"v_max": v_max, "v0": v_lo + (v_max - v_lo) * u[1],
               "phi0": self.reset_phi0 * (2 * u[2] - 1), "phidot0": self.reset_phidot0 * (2 * u[3] - 1)}
        if self.start_fraction > 0:  # 5단계 느린 출발 (난수를 따로 뽑아 2–3단계 설정의 분포·순서는 그대로)
            w = torch.rand(4, n, generator=generator, device=device)
            slow = w[0] < self.start_fraction
            a, b = self.start_speed
            v0s = torch.minimum(a + (b - a) * w[1], v_max)
            out["v0"] = torch.where(slow, v0s, out["v0"])
            out["phi0"] = torch.where(slow, self.start_phi0 * (2 * w[2] - 1), out["phi0"])
            out["phidot0"] = torch.where(slow, self.start_phidot0 * (2 * w[3] - 1), out["phidot0"])
        return out
