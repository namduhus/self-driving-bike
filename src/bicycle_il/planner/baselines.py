"""경로 예측 기준 모델 (4a 다중성 진단, 4b 기준선): MSE 회귀 MLP와 GMM(혼합 가우시안) MLP, 그리고 평가 지표.

입력 x: (B, D) float32 (window를 평탄화하고 train 통계로 정규화한 것). 출력 경로: (B, K, 2) ego frame [m], K = 20 (0.25 s 간격).
MSE 모델: ŷ = f(x). loss = mean((ŷ − y)²). 여러 정답이 있으면 조건부 평균(가운데)을 낸다.
GMM 모델: p(y | x) = Σ_m π_m N(y; μ_m, σ_m² I),  m = 1..M. μ_m: (K, 2), σ_m: 모드마다 스칼라(등방).
    NLL = −log Σ_m π_m N(y; μ_m, σ_m² I). 여러 정답을 모드 여러 개로 나눠 표현할 수 있다.
지표
    ADE = 시점 평균 유클리드 오차, FDE = 마지막 시점 오차, minADE_M = 모드 중 가장 가까운 것의 ADE.
    단봉 분포라도 M개 중 최선을 고르면 오차가 줄므로, minADE/ADE 비율은 상호작용 없는 window의 값과 함께 읽는다.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def mlp(d_in: int, hidden: list[int], d_out: int) -> nn.Sequential:
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, d_out))


class MapCNN(nn.Module):
    """ego 지도 조각 (B, 1, 96, 96) {0, 1} → (B, d_out). stride 2 합성곱 4번 (96 → 6), ReLU."""

    def __init__(self, d_out: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(),
            nn.Flatten(), nn.LazyLinear(d_out), nn.ReLU())

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        return self.net(m.float())  # uint8로 저장한 지도도 받는다


class _Conditioned(nn.Module):
    """벡터 입력 x (B, D)와 선택적 지도 m (B, 1, H, W)을 이어 붙인 조건 특징 (B, D + d_map)."""

    def __init__(self, use_map: bool, d_map: int):
        super().__init__()
        self.map_enc = MapCNN(d_map) if use_map else None
        self.d_extra = d_map if use_map else 0

    def condition(self, x: torch.Tensor, m: torch.Tensor | None) -> torch.Tensor:
        if self.map_enc is None:
            return x
        return torch.cat([x, self.map_enc(m)], dim=-1)


class MSEPlanner(_Conditioned):
    def __init__(self, d_in: int, hidden: list[int], horizon: int, use_map: bool = False, d_map: int = 128):
        super().__init__(use_map, d_map)
        self.horizon = horizon
        self.net = mlp(d_in + self.d_extra, hidden, horizon * 2)

    def forward(self, x: torch.Tensor, m: torch.Tensor | None = None) -> torch.Tensor:
        """(B, D) [+ 지도 (B, 1, H, W)] → (B, K, 2)."""
        return self.net(self.condition(x, m)).view(-1, self.horizon, 2)

    def loss(self, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor | None = None) -> torch.Tensor:
        return ((self(x, m) - y) ** 2).mean()


class GMMPlanner(_Conditioned):
    def __init__(self, d_in: int, hidden: list[int], horizon: int, modes: int, min_log_sigma: float = math.log(0.05),
                 init_spread: float = 2.0, init_path: torch.Tensor | None = None, use_map: bool = False, d_map: int = 128):
        """처음 경로 = init_path (K, 2) [m] (보통 train 정답의 평균) + 옆으로 c_m·init_spread·(k/K) (c_m은 −1…1 등간격).

        모든 모드가 같은 곳에서 출발하면 가장 가까운 모드 하나가 모든 정답을 가져가고 나머지는 죽는다(k-평균의 죽은 군집).
        또 출발 경로가 데이터에서 멀면(예: 원점에 머묾) 어느 정답에도 가장 가깝지 않은 모드가 그대로 죽는다
        (SDD에서 확인: init_path 없이 5개 중 1개가 죽음).
        """
        super().__init__(use_map, d_map)
        self.horizon, self.modes, self.min_log_sigma = horizon, modes, min_log_sigma
        self.net = mlp(d_in + self.d_extra, hidden, modes * (horizon * 2 + 2))
        with torch.no_grad():
            b = self.net[-1].bias.view(modes, horizon * 2 + 2)
            c = torch.linspace(-1.0, 1.0, modes) if modes > 1 else torch.zeros(1)
            lateral = c[:, None] * init_spread * torch.arange(1, horizon + 1) / horizon  # (M, K)
            b[:, : horizon * 2].view(modes, horizon, 2)[..., 1] += lateral
            if init_path is not None:
                b[:, : horizon * 2].view(modes, horizon, 2)[...] += init_path.to(b.dtype)

    def forward(self, x: torch.Tensor, m: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B, D) [+ 지도] → (log π (B, M), μ (B, M, K, 2), log σ (B, M))."""
        out = self.net(self.condition(x, m)).view(-1, self.modes, self.horizon * 2 + 2)
        mu = out[..., : self.horizon * 2].reshape(-1, self.modes, self.horizon, 2)
        log_pi = torch.log_softmax(out[..., -2], dim=-1)
        log_sigma = out[..., -1].clamp(min=self.min_log_sigma)
        return log_pi, mu, log_sigma

    def nll(self, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor | None = None) -> torch.Tensor:
        """평균 음의 로그우도 [nats / window]."""
        return gmm_nll(*self(x, m), y).mean()

    def loss(self, x: torch.Tensor, y: torch.Tensor, m: torch.Tensor | None = None) -> torch.Tensor:
        """가장 가까운 모드 m*에 정답을 배정하는 학습 loss (MTP 방식, 기억 기반 확인 필요):
            L = −log π_{m*} − log N(y; μ_{m*}, σ_{m*}² I) / d,   m* = argmin_m ‖μ_m − y‖²

        혼합 NLL만 쓰면 한 모드가 큰 σ로 두 갈래를 덮고 다른 모드의 π가 0으로 죽는다(장난감 문제에서 확인: 정답 ±1에
        모드 0, σ 0.71, π 0.999). 정답을 가장 가까운 모드에만 배정하면 모드가 k-평균처럼 갈래마다 나뉘고, π는 갈래의 빈도를 배운다.
        """
        log_pi, mu, log_sigma = self(x, m)
        sq = ((mu - y[:, None]) ** 2).sum(dim=(-1, -2))  # (B, M)
        best = sq.argmin(dim=-1, keepdim=True)
        d = y.shape[1] * y.shape[2]
        ls = log_sigma.gather(1, best)[:, 0]
        nll_best = 0.5 * sq.gather(1, best)[:, 0] * torch.exp(-2 * ls) + d * ls
        return (-log_pi.gather(1, best)[:, 0] + nll_best / d).mean()


def gmm_nll(log_pi: torch.Tensor, mu: torch.Tensor, log_sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(B,) −log Σ_m π_m N(y; μ_m, σ_m² I). y: (B, K, 2), 차원 d = 2K."""
    d = y.shape[1] * y.shape[2]
    sq = ((mu - y[:, None]) ** 2).sum(dim=(-1, -2))  # (B, M)
    log_n = -0.5 * sq * torch.exp(-2 * log_sigma) - d * log_sigma - 0.5 * d * math.log(2 * math.pi)
    return -torch.logsumexp(log_pi + log_n, dim=-1)


def ade(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(B, K, 2) → (B,)."""
    return (pred - y).norm(dim=-1).mean(dim=-1)


def fde(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (pred[:, -1] - y[:, -1]).norm(dim=-1)


def min_ade(modes: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """modes (B, M, K, 2) → (minADE (B,), 고른 모드 번호 (B,))."""
    e = (modes - y[:, None]).norm(dim=-1).mean(dim=-1)  # (B, M)
    v, i = e.min(dim=-1)
    return v, i


def collides(path: torch.Tensor, others: torch.Tensor, valid: torch.Tensor, radius: float) -> torch.Tensor:
    """예측 경로 (B, K, 2)가 같은 시점의 다른 agent 위치 others (B, N, K, 2, valid (B, N, K))와 radius 안으로 들어가는가 → (B,) bool."""
    d = (path[:, None] - others).norm(dim=-1)  # (B, N, K)
    return ((d < radius) & valid).flatten(1).any(dim=-1)
