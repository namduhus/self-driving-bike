"""2-2 경로: 무작위 경로 생성, 경로 기준 오차와 진행 거리, ego frame waypoint (엔진과 무관한 torch 함수).

정책은 경로 모양만 받고 속도는 스스로 정한다(상한 속도 v_max는 따로 준다). 이 파일은 경로 기하만 다룬다.

좌표와 부호 (asset·state_torch와 같음)
    평면 (x, y): env 로컬 좌표. 경로는 원점에서 +x 방향으로 출발한다. y는 왼쪽.
    ψ: x축 기준 반시계(왼쪽으로 돎)가 양수 [rad]. state_torch.yaw와 같다.
    곡률 κ = dψ/ds: 양수면 왼쪽으로 휜다 [1/m]. 반경 R = 1/|κ|.
    Meijaard 규약과의 관계: 오른쪽 조향 δ > 0이면 ψ̇ < 0. 정상 선회 기울기는 오른쪽 선회(κ < 0)에서 φ > 0.
    e_y: 경로 접선 기준 자전거가 왼쪽에 있으면 양수 [m]. e_ψ = ψ_bike − ψ_path, (−π, π]로 감음 [rad].

경로 텐서 (N = env 수, M = 점 수, dtype·device는 생성 인자를 따른다)
    xy (N, M, 2) [m], psi (N, M) [rad, 펼친 값], kappa (N, M) [1/m]. 점 i의 호 길이 s_i = i·ds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PathSpec:
    """무작위 경로의 분포 (configs/stage2/path_task.yaml의 path)."""

    ds: float  # 점 간격 [m]
    length: float  # 경로 길이 [m]. 에피소드 동안 갈 수 있는 거리 + waypoint 미리보기보다 길게
    start_straight: float  # 출발 직선 길이 [m]
    straight_length: tuple[float, float]  # 직선 구간 길이 범위 [m]
    straight_prob: float  # 구간이 직선일 확률
    kappa_range: tuple[float, float]  # 곡선 구간의 |κ| 범위 [1/m]
    turn_angle: tuple[float, float]  # 곡선 구간 하나에서 꺾는 각도 범위 [rad]. 구간 길이 = 각도 / |κ|
    max_arc_length: float  # 곡선 구간 길이 상한 [m] (완만한 곡선이 경로 전체를 차지하지 않게)
    ramp: float  # 구간 사이 곡률이 선형으로 바뀌는 길이 [m] (기울기를 바꿀 시간을 준다)

    @classmethod
    def from_config(cls, cfg: dict) -> "PathSpec":
        return cls(ds=cfg["ds_m"], length=cfg["length_m"], start_straight=cfg["start_straight_m"],
                   straight_length=tuple(cfg["straight_length_m"]), straight_prob=cfg["straight_prob"],
                   kappa_range=tuple(cfg["kappa_range_per_m"]),
                   turn_angle=tuple(math.radians(a) for a in cfg["turn_angle_deg"]),
                   max_arc_length=cfg["max_arc_length_m"], ramp=cfg["ramp_m"])

    @property
    def num_points(self) -> int:
        return int(math.ceil(self.length / self.ds)) + 1


@dataclass(frozen=True)
class Paths:
    xy: torch.Tensor  # (N, M, 2) [m]
    psi: torch.Tensor  # (N, M) [rad]
    kappa: torch.Tensor  # (N, M) [1/m]
    ds: float  # [m]

    @property
    def num_points(self) -> int:
        return self.xy.shape[1]

    def index(self, ids: torch.Tensor) -> "Paths":
        """env 일부만 고른 Paths (리셋한 env의 경로를 바꿔 끼울 때)."""
        return Paths(self.xy[ids], self.psi[ids], self.kappa[ids], self.ds)


def integrate(kappa: torch.Tensor, ds: float) -> Paths:
    """곡률 (N, M) → 원점에서 +x로 출발하는 경로.

    ψ는 사다리꼴 적분한다. 위치는 점 사이를 원호(그 사이 평균 곡률)로 보고 정확히 적분한다:
    현의 길이 = ds·sin(Δψ/2)/(Δψ/2), 방향 = 중간 각. 일정 곡률이면 원이 정확히 닫힌다.
    """
    dpsi = 0.5 * (kappa[:, 1:] + kappa[:, :-1]) * ds
    psi = torch.cat([torch.zeros_like(kappa[:, :1]), torch.cumsum(dpsi, dim=1)], dim=1)
    mid = 0.5 * (psi[:, 1:] + psi[:, :-1])
    chord = ds * torch.sinc(dpsi / (2 * math.pi))  # torch.sinc(x) = sin(πx)/(πx)
    dx, dy = chord * torch.cos(mid), chord * torch.sin(mid)
    zero = torch.zeros_like(kappa[:, :1])
    xy = torch.stack([torch.cat([zero, torch.cumsum(dx, 1)], 1), torch.cat([zero, torch.cumsum(dy, 1)], 1)], dim=-1)
    return Paths(xy, psi, kappa, ds)


def sample_segments(spec: PathSpec, n: int, generator: torch.Generator | None = None,
                    device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
                    kappa_max: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """출발 직선 뒤에 이을 구간들 → (길이 (n, k) [m], 곡률 (n, k) [1/m]). 경로 끝까지 덮을 만큼 k개.

    구간마다 확률 straight_prob로 직선(κ = 0, 길이 U[straight_length]),
    아니면 원호(κ = ±U[kappa_range], 좌우 같은 확률, 길이 = U[turn_angle] / |κ|, max_arc_length 이하)다.
    원호를 꺾는 각도로 뽑아서, 반경이 작아도 한 바퀴를 다 도는 코너가 나오지 않는다(교차로 회전·U턴 정도).
    kappa_max: curriculum용. 주면 kappa_range의 위 끝을 이 값으로 줄인다(아래 끝도 넘지 않게).
    """
    lo, hi = spec.kappa_range
    if kappa_max is not None:
        hi = min(hi, kappa_max)
        lo = min(lo, hi)
    shortest = min(spec.straight_length[0], spec.turn_angle[0] / max(hi, 1e-9), spec.max_arc_length)
    k = int(math.ceil(spec.length / max(shortest, spec.ds))) + 1  # 구간 수 (경로 끝까지 덮을 만큼)
    u = torch.rand(5, n, k, generator=generator, device=device, dtype=dtype)
    straight = u[0] < spec.straight_prob
    mag = lo + (hi - lo) * u[1]
    sign = torch.where(u[2] < 0.5, -1.0, 1.0).to(dtype)
    angle = spec.turn_angle[0] + (spec.turn_angle[1] - spec.turn_angle[0]) * u[3]
    arc = (angle / mag.clamp(min=1e-9)).clamp(max=spec.max_arc_length)
    line = spec.straight_length[0] + (spec.straight_length[1] - spec.straight_length[0]) * u[4]
    return torch.where(straight, line, arc), torch.where(straight, torch.zeros_like(mag), sign * mag)


def kappa_profile(spec: PathSpec, seg_len: torch.Tensor, seg_kappa: torch.Tensor) -> torch.Tensor:
    """출발 직선 + 구간들 (n, k) → 점마다의 곡률 (n, M).

    구간 사이는 길이 ramp의 이동 평균으로 κ가 선형으로 바뀐다. 원호가 ramp보다 짧으면 최대 곡률에 못 미친다.
    """
    n, m = seg_len.shape[0], spec.num_points
    bounds = spec.start_straight + torch.cumsum(seg_len, dim=1)  # (n, k) 구간 j의 끝 위치
    kap_seg = torch.cat([torch.zeros_like(seg_kappa[:, :1]), seg_kappa], dim=1)  # 0번 = 출발 직선

    s = torch.arange(m, device=seg_len.device, dtype=seg_len.dtype) * spec.ds
    starts = torch.cat([torch.full_like(bounds[:, :1], spec.start_straight), bounds], dim=1)  # 구간 j+1의 시작
    seg_id = torch.searchsorted(starts.contiguous(), s.expand(n, m).contiguous(), right=True)  # 0 = 출발 직선
    raw = torch.gather(kap_seg, 1, seg_id.clamp(max=kap_seg.shape[1] - 1))

    w = max(1, int(round(spec.ramp / spec.ds)))  # 이동 평균 창 (점 수)
    if w > 1:  # 끝값으로 덧대고 cumsum 차분으로 이동 평균 → 계단이 길이 ramp의 직선 경사가 된다
        left, right = w // 2, w - 1 - w // 2
        padded = torch.cat([raw[:, :1].expand(n, left), raw, raw[:, -1:].expand(n, right)], dim=1)
        c = torch.cat([torch.zeros_like(padded[:, :1]), torch.cumsum(padded, dim=1)], dim=1)
        raw = (c[:, w:] - c[:, :-w]) / w
    return raw


def sample_kappa(spec: PathSpec, n: int, generator: torch.Generator | None = None,
                 device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
                 kappa_max: float | None = None) -> torch.Tensor:
    """무작위 곡률 profile (n, M) = kappa_profile(sample_segments(...))."""
    return kappa_profile(spec, *sample_segments(spec, n, generator, device, dtype, kappa_max))


def generate(spec: PathSpec, n: int, generator: torch.Generator | None = None, device: torch.device | str = "cpu",
             dtype: torch.dtype = torch.float32, kappa_max: float | None = None) -> Paths:
    """무작위 경로 n개."""
    return integrate(sample_kappa(spec, n, generator, device, dtype, kappa_max), spec.ds)


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    """(−π, π]로 감는다."""
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def project(paths: Paths, p: torch.Tensor, psi_bike: torch.Tensor, idx_prev: torch.Tensor,
            back: int = 10, ahead: int = 40) -> dict[str, torch.Tensor]:
    """자전거 위치를 경로에 투영한다. 직전 투영점 근처 [idx_prev − back, idx_prev + ahead]에서만 찾는다.

    창 안에서 가장 가까운 점 i를 고르고, 그 점의 접선으로 보정한다.
        s = s_i + t·(p − P_i),  e_y = t × (p − P_i),  t = (cos ψ_i, sin ψ_i)
    점 간격 ds 안의 곡률 오차는 κ·ds²/8 수준이다(ds 0.1 m, κ 0.2에서 0.25 mm).
    창을 쓰는 이유: 경로가 자기 자신과 가까워지는 곳(S자, 되돌아오는 곡선)에서 엉뚱한 구간으로 건너뛰지 않게.
    한 정책 step(20 ms)에 7.5 m/s면 0.15 m를 가므로 ahead 40점(4 m)이면 충분하다.

    Args: p (N, 2) [m], psi_bike (N,) [rad], idx_prev (N,) long
    Returns: idx (N,) long, s (N,) [m], e_y (N,) [m], e_psi (N,) [rad]
    """
    n, m = paths.psi.shape
    offs = torch.arange(-back, ahead + 1, device=p.device)
    cand = (idx_prev[:, None] + offs[None, :]).clamp(0, m - 1)  # (N, C)
    pts = torch.gather(paths.xy, 1, cand[..., None].expand(-1, -1, 2))  # (N, C, 2)
    d2 = ((pts - p[:, None, :]) ** 2).sum(-1)
    j = d2.argmin(dim=1)
    idx = torch.gather(cand, 1, j[:, None])[:, 0]
    pi = paths.xy[torch.arange(n, device=p.device), idx]  # (N, 2)
    psi_i = torch.gather(paths.psi, 1, idx[:, None])[:, 0]
    tx, ty = torch.cos(psi_i), torch.sin(psi_i)
    d = p - pi
    s = idx.to(p.dtype) * paths.ds + tx * d[:, 0] + ty * d[:, 1]
    e_y = tx * d[:, 1] - ty * d[:, 0]
    return {"idx": idx, "s": s, "e_y": e_y, "e_psi": wrap_angle(psi_bike - psi_i)}


def points_at(paths: Paths, s: torch.Tensor) -> torch.Tensor:
    """호 길이 s (N, K) [m]의 경로 위 점 (N, K, 2). 점 사이는 선형 보간, 끝을 넘으면 끝점."""
    m = paths.num_points
    u = (s / paths.ds).clamp(0, m - 1)
    i0 = u.floor().long().clamp(max=m - 2)
    f = (u - i0.to(u.dtype))[..., None]
    gather = lambda i: torch.gather(paths.xy, 1, i[..., None].expand(-1, -1, 2))  # noqa: E731
    return (1 - f) * gather(i0) + f * gather(i0 + 1)


def kappa_at(paths: Paths, s: torch.Tensor) -> torch.Tensor:
    """호 길이 s (N, K) [m]의 곡률 (N, K) [1/m]. 점 사이는 선형 보간, 끝을 넘으면 끝값."""
    m = paths.num_points
    u = (s / paths.ds).clamp(0, m - 1)
    i0 = u.floor().long().clamp(max=m - 2)
    f = u - i0.to(u.dtype)
    return (1 - f) * torch.gather(paths.kappa, 1, i0) + f * torch.gather(paths.kappa, 1, i0 + 1)


def waypoints_ego(paths: Paths, s: torch.Tensor, p: torch.Tensor, psi_bike: torch.Tensor,
                  spacing: float, count: int) -> torch.Tensor:
    """지금 진행 거리 s에서 spacing, 2·spacing, …, count·spacing 앞의 경로 점을 자전거 기준 좌표로.

    Args: s (N,) [m], p (N, 2) [m], psi_bike (N,) [rad]
    Returns: (N, count, 2) [앞, 왼쪽] [m]. 자전거 진행 방향이 +앞, 왼쪽이 +.
    """
    ahead = s[:, None] + spacing * torch.arange(1, count + 1, device=s.device, dtype=s.dtype)[None, :]
    d = points_at(paths, ahead) - p[:, None, :]
    c, sn = torch.cos(psi_bike)[:, None], torch.sin(psi_bike)[:, None]
    return torch.stack([c * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + c * d[..., 1]], dim=-1)


def lean_limited_speed(kappa: torch.Tensor, phi_max: float, g: float = 9.81) -> torch.Tensor:
    """정상 선회 tan φ = v²·|κ| / g에서 기울기가 phi_max [rad]가 되는 속도 [m/s] (점질량 근사, 직선은 inf).

    무인 자전거의 실제 한계는 조향각·토크 한계와 과도 응답 때문에 이보다 낮을 수 있다. 분석·그림용이다.
    """
    return torch.sqrt(g * math.tan(phi_max) / kappa.abs().clamp(min=1e-9))
