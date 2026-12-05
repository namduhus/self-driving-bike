"""3단계 student 관측: 센서 이력 + 경로 + 상한 속도·구동 목표 속도 + 직전 행동. torch, env 배치 (Isaac 증류·MuJoCo 평가 공통).

변형 (configs/stage3/isaac_distill.yaml의 variants)
    teacher_obs: true   S0. student가 teacher와 같은 참 상태 관측을 본다 (증류 파이프라인 점검)
    sensors             쓸 센서 채널 이름 (아래 CHANNELS). φ는 어떤 변형에도 없다
    history             센서 이력 길이 H (정책 step 수, 50 Hz면 25 = 0.5 s). 1이면 이력 없음
    model               mlp | gru (gru는 history 1에 순환 상태가 기억을 맡는다)

센서 읽기 (bicycle_il.sensors.SensorModel.read 순서, (N, 9)): ω_b (3) [rad/s], f_b (3) [m/s²], δ [rad], δ̇ [rad/s], v_w [m/s]
스케일 (scale_sensors): ω / 60°/s, (f − (0, 0, g)) / g (직립 정지 = 0), δ / 30°, δ̇ / 180°/s, 속도는 teacher와 같은 (v − 4.5) / 2.5
관측 = [센서 이력 (H × C, 오래된 것 → 최신), waypoint / waypoint_scale (2K), v_max·v_ref 속도 스케일 (2), 직전 행동 (2)]
    teacher 관측(PathTask.observe)에서 φ, φ̇, δ, δ̇, v, e_y, e_ψ를 빼고 센서로 바꾼 것. e_y·e_ψ는 waypoint 기하에 들어 있다
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from bicycle_il.sensors import G, History

CHANNELS = {"gyro": (0, 1, 2), "accel": (3, 4, 5), "steer": (6,), "steer_rate": (7,), "wheel_speed": (8,)}
_GYRO_SCALE = math.radians(60.0)
_STEER_SCALE = math.radians(30.0)
_STEER_RATE_SCALE = math.radians(180.0)


@dataclass(frozen=True)
class StudentSpec:
    name: str
    teacher_obs: bool = False
    sensors: tuple[str, ...] = ()
    history: int = 1
    model: str = "mlp"

    @classmethod
    def from_config(cls, name: str, d: dict) -> "StudentSpec":
        spec = cls(name, teacher_obs=bool(d.get("teacher_obs", False)), sensors=tuple(d.get("sensors", ())),
                   history=int(d.get("history", 1)), model=str(d.get("model", "mlp")))
        bad = [s for s in spec.sensors if s not in CHANNELS]
        if bad or spec.model not in ("mlp", "gru") or spec.history < 1 or (not spec.teacher_obs and not spec.sensors):
            raise ValueError(f"student 변형 {name} 설정 오류: {d}")
        return spec

    @property
    def channels(self) -> list[int]:
        return [i for s in self.sensors for i in CHANNELS[s]]

    def obs_dim(self, task) -> int:
        """task: bicycle_il.rl.path_task.PathTask."""
        if self.teacher_obs:
            return task.obs_dim
        return self.history * len(self.channels) + 2 * task.waypoint_count + 2 + 2


def scale_sensors(y: torch.Tensor, speed_center: float, speed_half_range: float, g: float = G) -> torch.Tensor:
    """센서 읽기 (N, 9) → 대략 ±1 스케일 (N, 9)."""
    out = y.clone()
    out[:, 0:3] = y[:, 0:3] / _GYRO_SCALE
    out[:, 3:5] = y[:, 3:5] / g
    out[:, 5] = (y[:, 5] - g) / g
    out[:, 6] = y[:, 6] / _STEER_SCALE
    out[:, 7] = y[:, 7] / _STEER_RATE_SCALE
    out[:, 8] = (y[:, 8] - speed_center) / speed_half_range
    return out


class StudentObs:
    """env N개의 student 관측을 만든다. 정책 step마다 센서를 한 번 읽어 __call__에 넘긴다.

    reset(ids, y_ids): 그 env의 이력을 첫 읽기로 채운다 (과거가 없을 때 0보다 자연스러움). 같은 step의 __call__ 전에 부른다.
    """

    def __init__(self, spec: StudentSpec, task, n: int, device="cpu", dtype=torch.float32):
        self.spec, self.task = spec, task
        self.idx = torch.tensor(spec.channels, dtype=torch.long, device=device)
        self.hist = None if spec.teacher_obs else History(n, spec.history, len(spec.channels), device=device, dtype=dtype)

    def _scaled(self, y: torch.Tensor) -> torch.Tensor:
        return scale_sensors(y, self.task.speed_center, self.task.speed_half_range)[:, self.idx]

    def reset(self, ids: torch.Tensor, y_ids: torch.Tensor) -> None:
        if self.hist is not None and len(ids) > 0:
            self.hist.reset(ids, self._scaled(y_ids))

    def __call__(self, y: torch.Tensor, waypoints: torch.Tensor, v_max: torch.Tensor, v_ref: torch.Tensor,
                 prev_action: torch.Tensor, teacher_obs: torch.Tensor | None = None) -> torch.Tensor:
        """y (N, 9) 센서 읽기, waypoints (N, K, 2) [m] ego, v_max·v_ref (N,) [m/s], prev_action (N, 2) → (N, obs_dim)."""
        if self.spec.teacher_obs:
            if teacher_obs is None:
                raise ValueError("S0(teacher_obs)에는 teacher 관측이 필요하다")
            return teacher_obs
        n = y.shape[0]
        h = self.hist.push(self._scaled(y)).reshape(n, -1)
        t = self.task
        sp = lambda u: ((u - t.speed_center) / t.speed_half_range)[:, None]  # noqa: E731
        return torch.cat([h, (waypoints / t.waypoint_scale).reshape(n, -1), sp(v_max), sp(v_ref),
                          prev_action.clamp(-1.0, 1.0)], dim=-1)
