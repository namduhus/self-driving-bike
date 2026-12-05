"""경로 판단 flow matching planner (4b 본안). 조건부 flow matching, 직선 확률 경로 (rectified flow 형태).

정규화: 정답 경로 y (B, K, 2) [m]를 train의 시점·좌표별 평균·표준편차로 x₁ = (y − μ)/σ로 바꿔 학습하고, 생성한 뒤 되돌린다.
학습 (Lipman et al. 2023 flow matching, Liu et al. 2023 rectified flow의 직선 경로. 기억 기반, 원문 대조 필요)
    x₀ ~ N(0, I),  τ ~ U[0, 1],  x_τ = (1 − τ) x₀ + τ x₁
    목표 속도 u = x₁ − x₀ (x_τ를 τ로 미분한 것)
    loss = ‖v_θ(x_τ, τ, c) − u‖² 평균.   c = 조건(과거, ego 상태, goal, 주변 agent [, 지도])
생성: x(0) = x₀ ~ N(0, I)에서 dx/dτ = v_θ(x, τ, c)를 Euler로 τ = 0 → 1 적분 (steps 번). 표본을 여러 개 뽑으면 여러 정답을 낸다.
    MSE는 같은 c의 정답 평균 하나를, GMM은 정해진 M개 모드를 내지만, flow matching은 분포에서 원하는 만큼 표본을 뽑는다.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from bicycle_il.planner.baselines import _Conditioned, mlp
from bicycle_il.planner.codecs import IdentityCodec


def time_embedding(tau: torch.Tensor, dim: int) -> torch.Tensor:
    """τ (B,) ∈ [0, 1] → (B, dim) 사인·코사인 (주파수 1 … 1000 로그 간격)."""
    half = dim // 2
    freq = torch.exp(torch.linspace(0.0, math.log(1000.0), half, device=tau.device, dtype=tau.dtype))
    a = tau[:, None] * freq[None] * 2 * math.pi
    return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class FiLMResBlock(nn.Module):
    """1D 합성곱 잔차 블록. 조건(τ 임베딩 + c)으로 채널마다 scale·shift (FiLM)."""

    def __init__(self, ch: int, cond_dim: int, k: int):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, ch), nn.GroupNorm(8, ch)
        self.c1, self.c2 = nn.Conv1d(ch, ch, k, padding=k // 2), nn.Conv1d(ch, ch, k, padding=k // 2)
        self.film = nn.Linear(cond_dim, 2 * ch)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        a = self.c1(nn.functional.mish(self.n1(h)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        a = a * (1 + scale[..., None]) + shift[..., None]
        return h + self.c2(nn.functional.mish(self.n2(a)))


class TemporalConvField(nn.Module):
    """시간축 합성곱 속도장 (Diffusion Policy의 조건부 1D 합성곱 방식을 줄인 것, 기억 기반).

    z (B, L, C) → (B, L, C). 이웃 시점을 함께 처리해 시간축으로 매끄러운 출력을 유도한다.
    """

    def __init__(self, c: int, cond_dim: int, ch: int = 128, blocks: int = 4, k: int = 5):
        super().__init__()
        self.inp = nn.Conv1d(c, ch, k, padding=k // 2)
        self.blocks = nn.ModuleList([FiLMResBlock(ch, cond_dim, k) for _ in range(blocks)])
        self.out = nn.Conv1d(ch, c, 1)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.inp(z.transpose(1, 2))
        for b in self.blocks:
            h = b(h, cond)
        return self.out(nn.functional.mish(h)).transpose(1, 2)


class FlowPlanner(_Conditioned):
    def __init__(self, d_in: int, hidden: list[int], horizon: int, y_mean: torch.Tensor, y_std: torch.Tensor,
                 cond_dim: int = 256, t_dim: int = 32, use_map: bool = False, d_map: int = 128,
                 codec=None, net: str = "mlp", conv_channels: int = 128, conv_blocks: int = 4):
        """codec: 출력 표현 (bicycle_il.planner.codecs, 기본 IdentityCodec). y_mean, y_std: train 잠재 z = codec.encode(y)의
        원소별 평균·표준편차 (codec.shape). net: 속도장 망 "mlp"(잠재를 펴서) | "conv"(시간축 합성곱)."""
        super().__init__(use_map, d_map)
        self.codec = codec if codec is not None else IdentityCodec(horizon)
        self.horizon, self.t_dim, self.net_type = horizon, t_dim, net
        self.zshape = self.codec.shape
        dz = self.zshape[0] * self.zshape[1]
        self.cond = mlp(d_in + self.d_extra, [cond_dim], cond_dim)
        if net == "mlp":
            self.net = mlp(dz + t_dim + cond_dim, hidden, dz)
        elif net == "conv":
            self.net = TemporalConvField(self.zshape[1], t_dim + cond_dim, conv_channels, conv_blocks)
        else:
            raise ValueError(net)
        self.register_buffer("y_mean", y_mean.reshape(-1).float().clone())
        self.register_buffer("y_std", y_std.reshape(-1).float().clamp(min=1e-3).clone())

    def encode(self, x: torch.Tensor, m: torch.Tensor | None) -> torch.Tensor:
        return self.cond(self.condition(x, m))

    def velocity(self, xt: torch.Tensor, tau: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """정규화한 잠재 (B, L·C), (B,), (B, cond_dim) → (B, L·C)."""
        te = time_embedding(tau, self.t_dim)
        if self.net_type == "mlp":
            return self.net(torch.cat([xt, te, c], dim=-1))
        return self.net(xt.view(len(xt), *self.zshape), torch.cat([te, c], dim=-1)).reshape(len(xt), -1)

    def to_latent(self, y: torch.Tensor) -> torch.Tensor:
        return (self.codec.encode(y).reshape(len(y), -1) - self.y_mean) / self.y_std

    def from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.codec.decode((z * self.y_std + self.y_mean).view(len(z), *self.zshape))

    def loss(self, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor | None = None,
             generator: torch.Generator | None = None) -> torch.Tensor:
        """flow matching loss. generator(CPU)를 주면 잡음·τ가 정해진다(검증용)."""
        x1 = self.to_latent(y)
        x0 = torch.randn(x1.shape, generator=generator).to(x1.device)
        tau = torch.rand(len(x1), generator=generator).to(x1.device)
        xt = (1 - tau[:, None]) * x0 + tau[:, None] * x1
        return ((self.velocity(xt, tau, self.encode(x, m)) - (x1 - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, x: torch.Tensor, m: torch.Tensor | None = None, n_samples: int = 5, steps: int = 10,
               generator: torch.Generator | None = None) -> torch.Tensor:
        """조건마다 표본 n_samples개 → (B, S, K, 2) [m]. Euler steps번 적분한 잠재를 codec으로 경로로 바꾼다."""
        b = len(x)
        c = self.encode(x, m).repeat_interleave(n_samples, dim=0)
        z = torch.randn((b * n_samples, self.y_mean.numel()), generator=generator).to(x.device)
        for i in range(steps):
            tau = torch.full((len(z),), i / steps, device=x.device)
            z = z + self.velocity(z, tau, c) / steps
        return self.from_latent(z).view(b, n_samples, self.horizon, 2)


    @property
    def latent_dim(self) -> int:
        """시작 잡음 z의 차원 (= 정규화한 잠재 크기)."""
        return int(self.y_mean.numel())

    @torch.no_grad()
    def decode(self, c: torch.Tensor, z0: torch.Tensor, steps: int = 10) -> torch.Tensor:
        """조건 벡터 c (B, cond_dim) (= encode 결과)와 시작 잡음 z0 (B, latent_dim) → 경로 (B, K, 2) [m].

        sample()과 같은 Euler 적분이고 잡음만 밖에서 준다. 같은 c·z0면 결과가 같다 (적분은 결정적).
        잡음 공간 RL(DSRL: 가중치는 고정하고 시작 잡음을 고르는 정책을 학습)의 행동 → 경로 변환."""
        z = z0.to(device=c.device, dtype=c.dtype)
        for i in range(steps):
            tau = torch.full((len(z),), i / steps, device=c.device)
            z = z + self.velocity(z, tau, c) / steps
        return self.from_latent(z).view(len(z0), self.horizon, 2)


def medoid(samples: torch.Tensor) -> torch.Tensor:
    """표본 (B, S, K, 2) 중 다른 표본들과의 평균 거리가 가장 작은 것 (B, K, 2). 단일 경로가 필요할 때의 대표값."""
    d = (samples[:, :, None] - samples[:, None]).norm(dim=-1).mean(dim=-1)  # (B, S, S)
    i = d.mean(dim=-1).argmin(dim=-1)
    return samples[torch.arange(len(samples)), i]


def densest(samples: torch.Tensor, k: int = 5) -> torch.Tensor:
    """표본 (B, S, K, 2) 중 가장 가까운 k개 표본과의 평균 거리가 가장 작은 것 (B, K, 2): 가장 붐비는 갈래 안의 표본.

    medoid는 모든 표본과의 평균 거리를 쓰므로 표본이 두 갈래로 나뉘면 그 사이(어느 갈래도 아닌 곳)의 표본을 고를 수 있다.
    """
    d = (samples[:, :, None] - samples[:, None]).norm(dim=-1).mean(dim=-1)  # (B, S, S)
    knn = d.topk(min(k + 1, d.shape[-1]), dim=-1, largest=False).values[..., 1:].mean(-1)  # 자기 자신(거리 0) 제외
    return samples[torch.arange(len(samples)), knn.argmin(-1)]
