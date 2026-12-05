"""5단계 조향 모터 모델: 정책의 조향각 목표 δ* → (지연 → 1차 지연 → 속도 제한) → 관절 PD 목표. torch, env 배치.

실제 조향 모터는 명령을 바로 따라가지 못한다. 실측이 없어 가정 범위에서 env마다 값을 뽑아 학습한다 (domain randomization,
2026-11-27 결정): 지연 0–1 정책 step (0–20 ms), 1차 지연 시간상수 τ 0–60 ms, 속도 제한 300–600 °/s.
정책 step(dt)마다 한 번 (그 사이 물리 step에서는 PD 목표가 일정)
    u = 지연 d step 전의 δ*          (d ∈ {0, 1})
    y ← y + (1 − e^{−dt/τ})(u − y)   (τ = 0이면 y = u. 일정 입력에 대한 정확한 이산화)
    y ← y_prev + clip(y − y_prev, ±rate·dt)
reset: y = 0, 지연 버퍼 = 0 (똑바로 선 조향). 텐서 (N,) [rad], dtype·device는 생성 때 정한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SteerMotorSpec:
    delay_steps: tuple[int, int]  # 정수 범위 [lo, hi] (둘 다 포함)
    tau_s: tuple[float, float]  # [s]
    rate: tuple[float, float]  # [rad/s]

    @classmethod
    def from_config(cls, d: dict | None) -> "SteerMotorSpec | None":
        """configs의 steer_motor 절 {delay_steps, tau_s, rate_deg_s} (각각 [lo, hi]). None이면 모터 없음 (2–3단계와 같음)."""
        if not d:
            return None
        return cls(tuple(int(x) for x in d["delay_steps"]), tuple(float(x) for x in d["tau_s"]),
                   tuple(math.radians(float(x)) for x in d["rate_deg_s"]))

    @classmethod
    def fixed(cls, delay_steps: int, tau_s: float, rate_deg_s: float) -> "SteerMotorSpec":
        r = math.radians(rate_deg_s)
        return cls((delay_steps, delay_steps), (tau_s, tau_s), (r, r))


class SteerMotor:
    def __init__(self, spec: SteerMotorSpec, n: int, dt: float, device="cpu", dtype=torch.float32,
                 generator: torch.Generator | None = None):
        self.spec, self.n, self.dt, self.gen = spec, n, float(dt), generator
        f = dict(device=device, dtype=dtype)
        self.delay = torch.zeros(n, dtype=torch.long, device=device)
        self.alpha = torch.ones(n, **f)  # 1 − e^{−dt/τ}
        self.rate = torch.full((n,), spec.rate[1], **f)
        self.prev_cmd = torch.zeros(n, **f)
        self.y = torch.zeros(n, **f)
        self.reset(torch.arange(n, device=device))

    def reset(self, ids: torch.Tensor) -> None:
        """env ids의 모터 값을 새로 뽑고 상태를 0으로."""
        k = len(ids)
        if k == 0:
            return
        dev, dt = self.y.device, self.y.dtype
        u = torch.rand(3, k, generator=self.gen).to(device=dev, dtype=dt)
        lo, hi = self.spec.delay_steps
        self.delay[ids] = torch.clamp((lo + u[0] * (hi - lo + 1)).floor().long(), lo, hi)
        tau = self.spec.tau_s[0] + u[1] * (self.spec.tau_s[1] - self.spec.tau_s[0])
        self.alpha[ids] = torch.where(tau > 1e-9, 1.0 - torch.exp(-self.dt / tau.clamp(min=1e-9)), torch.ones_like(tau))
        self.rate[ids] = self.spec.rate[0] + u[2] * (self.spec.rate[1] - self.spec.rate[0])
        self.prev_cmd[ids] = 0.0
        self.y[ids] = 0.0

    def step(self, cmd: torch.Tensor) -> torch.Tensor:
        """조향각 목표 δ* (N,) [rad] → PD 목표 (N,) [rad]."""
        u = torch.where(self.delay > 0, self.prev_cmd, cmd)
        self.prev_cmd = cmd.detach().clone()
        y_lag = self.y + self.alpha * (u - self.y)
        lim = self.rate * self.dt
        self.y = self.y + torch.maximum(torch.minimum(y_lag - self.y, lim), -lim)
        return self.y.clone()
