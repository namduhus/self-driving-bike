"""경로 출력 표현(codec): 경로 y (B, K, 2) [m] ↔ 생성 모델이 다루는 잠재 z (B, L, C). torch.

경로는 ego frame, 0.25 s 간격 K점, 원점(현재 위치)은 포함하지 않는다. 구간 변위 Δp_k = p_k − p_{k−1} (p_0 = 0).
- IdentityCodec: z = y (L = K, C = 2). 지금까지의 방식
- DCTCodec: 구간 변위의 시간축 DCT 저주파 계수 n개 (L = n, C = 2). 위치 = 복원한 변위의 누적합
    고주파(빠른 흔들림)가 표현에 없어서 매끄러움이 구조로 보장된다. 위치에 바로 DCT를 쓰면 원점에서 멀어지는 경향(ramp) 때문에
    끝부분 오차가 커서(SDD n = 6: 평균 11.5 cm, 최대 1.5 m) 변위에 쓴다(평균 3.4 cm, 95% 9.5 cm).
- KinematicCodec: z = [구간 속도 s_k, 진행 방향 각속도 ω_k] (L = K, C = 2). 적분해 경로를 만든다
    ψ_k = Σ_{j≤k} ω_j dt (ψ_0 = 0 = ego 진행 방향), Δp_k = s_k dt (cos ψ_k, sin ψ_k)
    decode에서 무인 자전거 한계를 잘라 지킨다: s ≥ v_min, |κ| = |ω|/s ≤ κ_max, s²|κ| ≤ g tan φ_max
    → 생성한 경로는 0.25 s 구간 단위로도 실행 가능하다(구조로 보장). 방향은 각속도를 적분하므로 매끄럽다.
"""

from __future__ import annotations

import math

import torch

G = 9.81


def _increments(y: torch.Tensor) -> torch.Tensor:
    return torch.diff(torch.cat([torch.zeros_like(y[:, :1]), y], dim=1), dim=1)


class IdentityCodec:
    def __init__(self, horizon: int):
        self.shape = (horizon, 2)

    def encode(self, y: torch.Tensor) -> torch.Tensor:
        return y

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z


class DCTCodec:
    def __init__(self, horizon: int, n: int):
        k = torch.arange(horizon, dtype=torch.float64)
        D = math.sqrt(2.0 / horizon) * torch.cos(math.pi * (k[None] + 0.5) * k[:, None] / horizon)
        D[0] /= math.sqrt(2.0)  # 정규직교 DCT-II (행 = 주파수)
        self.D = D[:n].float()  # (n, K)
        self.shape = (n, 2)

    def encode(self, y: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nk,bkc->bnc", self.D.to(y.device), _increments(y))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(torch.einsum("nk,bnc->bkc", self.D.to(z.device), z), dim=1)


class KinematicCodec:
    def __init__(self, horizon: int, dt: float, v_min: float, kappa_max: float, phi_max_deg: float):
        self.dt, self.v_min, self.kappa_max = dt, v_min, kappa_max
        self.lat_acc_max = G * math.tan(math.radians(phi_max_deg))  # s²|κ| ≤ g tan φ_max
        self.shape = (horizon, 2)

    def encode(self, y: torch.Tensor) -> torch.Tensor:
        inc = _increments(y)
        speed = inc.norm(dim=-1) / self.dt
        heading = torch.atan2(inc[..., 1], inc[..., 0])
        prev = torch.cat([torch.zeros_like(heading[:, :1]), heading[:, :-1]], dim=1)
        dpsi = torch.atan2(torch.sin(heading - prev), torch.cos(heading - prev))  # (−π, π]로 감음
        return torch.stack([speed, dpsi / self.dt], dim=-1)

    def limit(self, z: torch.Tensor) -> torch.Tensor:
        """무인 자전거 한계 안으로 자른 [s, ω]."""
        s = z[..., 0].clamp(min=self.v_min)
        w_max = torch.minimum(self.kappa_max * s, self.lat_acc_max / s)
        return torch.stack([s, torch.maximum(torch.minimum(z[..., 1], w_max), -w_max)], dim=-1)

    def decode(self, z: torch.Tensor, clip: bool = True) -> torch.Tensor:
        z = self.limit(z) if clip else z
        psi = torch.cumsum(z[..., 1] * self.dt, dim=1)
        step = z[..., 0:1] * self.dt * torch.stack([torch.cos(psi), torch.sin(psi)], dim=-1)
        return torch.cumsum(step, dim=1)


def make_codec(name: str, horizon: int, dt: float = 0.25, dct_n: int = 6, feas: dict | None = None):
    """설정 이름 → codec. feas: 실행 가능성 한계(v_min_m_s, kappa_max_per_m, phi_max_deg), kinematic에 필요."""
    if name == "identity":
        return IdentityCodec(horizon)
    if name == "dct":
        return DCTCodec(horizon, dct_n)
    if name == "kinematic":
        return KinematicCodec(horizon, dt, feas["v_min_m_s"], feas["kappa_max_per_m"], feas["phi_max_deg"])
    raise ValueError(name)
