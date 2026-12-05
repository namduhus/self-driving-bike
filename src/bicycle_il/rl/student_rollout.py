"""3단계 센서 student를 MuJoCo 경로 주행(mujoco_rollout.path_rollout)의 controller로 돌린다 (Mac 평가).

Isaac 증류 환경(isaac/.../env_distill.py)과 같은 순서로 센서를 읽는다. 정책 step마다, path_rollout이 teacher 관측을 만든 같은 상태에서
    sim.rigid_state() → SensorModel.read (잡음·바이어스·진동) → StudentObs (센서 이력, waypoint, v_max, v_ref, 직전 행동)
    → StudentPolicy (MLP 또는 GRU, 결정적 평균) → 행동 (2,)
에피소드 첫 step (start() 뒤 첫 호출): SensorModel.reset(그 상태) → 첫 가속도 = 중력만, StudentObs 이력을 첫 읽기로 채움,
    GRU 은닉 상태 0. Isaac은 reset 때 시뮬레이터에 쓴 초기 상태로 첫 읽기를 하는데, MuJoCo의 sim.reset 직후 상태가 그것이다.
teacher(선택): 같은 상태의 참 상태 관측으로 teacher 행동도 계산한다. student와의 차이 = 증류 정답과의 차이 (학습 때 behavior loss와
    같은 양을, student가 직접 몬 MuJoCo 궤적 위에서 잰 것).

텐서: 센서·관측·정책은 float32 (Isaac 학습과 같음), CPU, env 1개.
"""

from __future__ import annotations

import numpy as np
import torch

from bicycle_il.rl.student import StudentObs, StudentSpec
from bicycle_il.sensors import SensorModel, SensorSpec, VibrationSpec

_F32 = dict(dtype=torch.float32)


class StudentController:
    """path_rollout의 controller(obs, info). 에피소드마다 start()를 먼저 부른다.

    policy: obs (1, obs_dim) → (1, 2), reset() (StudentPolicy). teacher: obs (1, teacher_obs_dim) → (1, 2) (ActorMLP) 또는 None.
    seed: 에피소드 잡음 seed. 같은 seed면 student가 달라도 바이어스·진동 주파수가 같다 (짝지은 비교).
    record=True면 log에 t, phi (참값), y (센서 읽기 (9,), transform 전), a (student), a_teacher를 쌓는다.
    transform(선택): 센서 읽기 (1, 9) → (1, 9). 정책 입력 직전에 적용한다 (원인 진단용 개입, 예: 한 채널을 0으로).
    """

    def __init__(self, sim, task, spec: StudentSpec, policy, sensor_spec: SensorSpec, wheel_radius: float,
                 vibration: VibrationSpec | None = None, teacher=None, record: bool = False, transform=None):
        self.sim, self.task, self.spec, self.policy, self.teacher = sim, task, spec, policy, teacher
        self.transform = transform
        self.gen = torch.Generator()
        self.sensors = SensorModel(sensor_spec, 1, wheel_radius, generator=self.gen, vibration=vibration, **_F32)
        self.obs = StudentObs(spec, task, 1, **_F32)
        self.record = record
        dim = spec.obs_dim(task)
        if policy.obs_dim != dim:
            raise ValueError(f"student {spec.name}: 체크포인트 관측 {policy.obs_dim}개 ≠ 변형 설정으로 만든 관측 {dim}개")
        self.start(0)

    def start(self, seed: int) -> None:
        self.gen.manual_seed(int(seed))
        self.first = True
        self.prev_a = torch.zeros(1, 2, **_F32)
        self.policy.reset()
        self.sq_err = np.zeros(2)  # teacher와의 행동 차 제곱 합 (조향, 속도)
        self.steps = 0
        self.log = {k: [] for k in ("t", "phi", "y", "a", "a_teacher")}

    def __call__(self, obs: torch.Tensor, info: dict) -> np.ndarray:
        st = self.sim.rigid_state()
        t = lambda a: torch.as_tensor(np.atleast_1d(a), **_F32)  # noqa: E731
        q, vo, w = t(st["quat_xyzw"])[None], t(st["lin_vel_origin_world"])[None], t(st["omega_world"])[None]
        steer, hub = t(st["steer"]), t(st["rear_hub_rate"])
        ids = torch.zeros(1, dtype=torch.long)
        if self.first:
            self.sensors.reset(ids, q, vo, w, steer)
        y_raw = self.sensors.read(q, vo, w, steer, hub)
        y = y_raw if self.transform is None else self.transform(y_raw)
        if self.first:
            self.obs.reset(ids, y)
            self.first = False
        teacher_obs = obs.to(torch.float32)
        o = self.obs(y, t(info["wp"])[None], t(info["v_max"]), t(info["v_ref"]), self.prev_a, teacher_obs=teacher_obs)
        a = self.policy(o)
        self.prev_a = a
        a_np = a[0].numpy().astype(float)
        if self.teacher is not None:
            a_t = self.teacher(teacher_obs)[0].numpy().astype(float)
            self.sq_err += (np.clip(a_np, -1, 1) - np.clip(a_t, -1, 1)) ** 2
        self.steps += 1
        if self.record:
            self.log["t"].append(info.get("t", np.nan))
            self.log["phi"].append(float(info["x"][0]))
            self.log["y"].append(y_raw[0].numpy().copy())
            self.log["a"].append(a_np)
            if self.teacher is not None:
                self.log["a_teacher"].append(a_t)
        return a_np

    def action_mse(self) -> list[float] | None:
        """에피소드 동안 student와 teacher 행동 차 제곱 평균 [조향, 속도] (행동 범위 [−1, 1]로 자른 뒤). teacher가 없으면 None."""
        if self.teacher is None or self.steps == 0:
            return None
        return (self.sq_err / self.steps).tolist()
