"""2-2 실험 1: domain randomization(DR). 짐(질량·위치)과 노면 마찰을 env마다 뽑고, 짐을 뒷 차체 강체에 합친다.

물리 엔진과 무관한 계산만 둔다. Isaac 경로 추종 환경과 MuJoCo 평가가 같은 함수를 쓴다.

좌표
    asset 좌표: 기준 자세(똑바로 선 자세), 뒷바퀴 접지점 원점, x 전방, y 왼쪽, z 위 [m] (bicycle_il.assets.bicycle)
    뒷 차체 body 좌표: 원점이 뒷바퀴 중심(asset.rear_hub)이고 축이 asset 축과 같다 → p_body = p_asset − rear_hub
짐
    균일 밀도 상자 하나 (질량 m_p, 크기 size, 축은 body 축과 같음). 프레임에 고정된 짐(바구니·짐받이)이라 뒷 차체에 합친다.
    합성 (평행축 정리, S(d) = (d·d) E − d dᵀ):
        m' = m + m_p
        c' = (m c + m_p p) / m'
        I' = I + m S(c − c') + I_p + m_p S(p − c')      (I, I_p, I': 각자의 질량중심 기준, body 축)
마찰
    env마다 μ 하나를 그 env의 모든 충돌 형상(바퀴, 바닥)에 쓴다. MuJoCo는 접촉한 두 형상 마찰 중 큰 값을 쓰므로
    바퀴만 낮추면 바닥 μ가 그대로 남는다 (2026-11-23 MuJoCo 확인: 바퀴 0.3·바닥 2.0은 둘 다 2.0과 같은 궤적).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PayloadSpec:
    mass: tuple[float, float]  # [kg] U[lo, hi]
    x_frac: tuple[float, float]  # 짐 질량중심의 x / 휠베이스 w. 0 = 뒷바퀴 접지점 위, 1 = 앞바퀴 접지점 위
    height: tuple[float, float]  # 짐 질량중심 높이 [m]
    size: tuple[float, float, float]  # 상자 크기 (x, y, z) [m]. 자기 관성에만 쓴다

    @classmethod
    def from_config(cls, cfg: dict) -> "PayloadSpec":
        return cls(mass=tuple(cfg["mass_kg"]), x_frac=tuple(cfg["x_frac_wheelbase"]), height=tuple(cfg["height_m"]),
                   size=tuple(cfg["size_m"]))


@dataclass(frozen=True)
class Randomization:
    """None인 항목은 무작위화하지 않는다."""

    payload: PayloadSpec | None
    friction: tuple[float, float] | None  # μ ~ U[lo, hi]

    @classmethod
    def from_config(cls, cfg: dict | None) -> "Randomization | None":
        """configs/stage2/isaac_path_dr.yaml의 randomization 절. 없거나 비어 있으면 None (DR 없음)."""
        if not cfg:
            return None
        p, f = cfg.get("payload"), cfg.get("friction")
        return cls(payload=PayloadSpec.from_config(p) if p else None, friction=tuple(f) if f else None)


def _uniform(lo_hi: tuple[float, float], n: int, generator, device, dtype) -> torch.Tensor:
    lo, hi = lo_hi
    return lo + (hi - lo) * torch.rand(n, generator=generator, device=device, dtype=dtype)


def sample_payload(spec: PayloadSpec, n: int, wheelbase: float, generator: torch.Generator | None = None,
                   device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    """→ mass (n,) [kg], pos (n, 3) asset 좌표 짐 질량중심 [m] (y = 0)."""
    kw = dict(generator=generator, device=device, dtype=dtype)
    mass = _uniform(spec.mass, n, **kw)
    x = _uniform(spec.x_frac, n, **kw) * wheelbase
    z = _uniform(spec.height, n, **kw)
    return {"mass": mass, "pos": torch.stack([x, torch.zeros_like(x), z], dim=-1)}


def sample_friction(friction: tuple[float, float], n: int, generator: torch.Generator | None = None,
                    device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """→ μ (n,)."""
    return _uniform(friction, n, generator, device, dtype)


def box_inertia(mass: torch.Tensor, size: tuple[float, float, float]) -> torch.Tensor:
    """균일 상자의 질량중심 기준 관성 (..., 3, 3) [kg·m²]. mass: (...,)."""
    a, b, c = (float(s) ** 2 for s in size)
    diag = torch.tensor([b + c, a + c, a + b], dtype=mass.dtype, device=mass.device) / 12.0
    return torch.diag_embed(mass[..., None] * diag)


def shift_matrix(d: torch.Tensor) -> torch.Tensor:
    """평행축 정리 S(d) = (d·d) E − d dᵀ. d: (..., 3) → (..., 3, 3)."""
    eye = torch.eye(3, dtype=d.dtype, device=d.device)
    return (d * d).sum(-1)[..., None, None] * eye - d[..., :, None] * d[..., None, :]


def add_payload(mass: torch.Tensor, com: torch.Tensor, inertia: torch.Tensor, payload_mass: torch.Tensor,
                payload_pos: torch.Tensor, payload_size: tuple[float, float, float]
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """강체 (mass (n,), com (n, 3), inertia (n, 3, 3) 질량중심 기준)에 짐 상자를 합친다. 모든 좌표는 같은 좌표계.

    payload_mass (n,) [kg], payload_pos (n, 3) [m]. 짐 0 kg이면 입력을 그대로 돌려준다.
    Returns: mass' (n,), com' (n, 3), inertia' (n, 3, 3) (새 질량중심 기준)
    """
    m_new = mass + payload_mass
    com_new = (mass[:, None] * com + payload_mass[:, None] * payload_pos) / m_new[:, None]
    inertia_new = (inertia + mass[:, None, None] * shift_matrix(com - com_new)
                   + box_inertia(payload_mass, payload_size) + payload_mass[:, None, None] * shift_matrix(payload_pos - com_new))
    return m_new, com_new, inertia_new
