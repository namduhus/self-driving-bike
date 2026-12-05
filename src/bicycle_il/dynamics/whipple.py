"""선형화 Whipple 자전거 모델 (Meijaard, Papadopoulos, Ruina, Schwab 2007, Proc. R. Soc. A).

운동 방정식 (논문 eq. 1, 직진 등속 주행 근처에서 선형화):

    M q̈ + v·C1 q̇ + (g·K0 + v²·K2) q = f

    q = [φ, δ]        roll 각, 조향각                [rad]
    f = [T_φ, T_δ]    roll 방향 외란 토크, 조향 토크   [N·m]
    v                 뒷바퀴 전진 속도                 [m/s]  (모델 안에서는 상수 파라미터)

좌표·부호 규약 (Meijaard 2007):
    - 기준 좌표계는 x 전방, y 오른쪽, z 아래인 오른손 좌표계다.
    - φ > 0 이면 오른쪽으로 기울어진 것이다 (x축 기준 양의 회전).
    - δ > 0 이면 오른쪽으로 조향한 것이다 (아래를 향한 조향축 기준 양의 회전).

상태공간 표현 (이 모듈의 규약):
    x = [φ, δ, φ̇, δ̇]   shape (4,)
    ẋ = A(v) x + B f    A: (4, 4), B: (4, 2), 열 순서는 [T_φ, T_δ]

자전거 밖에서 붙는 속도 무관 강성·감쇠(예: 조향 PD)는 C_ext, K_ext로 더한다 (with_steer_pd):
    M q̈ + (v·C1 + C_ext) q̇ + (g·K0 + v²·K2 + K_ext) q = f

배열은 모두 numpy float64다. 학습용 batched 시뮬레이터(torch)는 이 행렬을 받아서 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq


@dataclass(frozen=True)
class BenchmarkParams:
    """Meijaard 2007 Table 1의 benchmark 자전거 파라미터 (SI 단위).

    관성 텐서는 각 강체의 질량중심 기준, 기준 좌표계 축 방향이다.
    위치 (x, z)는 뒷바퀴 접지점 기준이며 z는 아래가 양수라서 높이는 음수로 쓴다.
    """

    # 기하
    w: float = 1.02  # wheel base [m]
    c: float = 0.08  # trail [m]
    lam: float = np.pi / 10.0  # 조향축 기울기 (수직에서 뒤로) [rad] = 18°
    g: float = 9.81  # 중력가속도 [m/s²]

    # 뒷바퀴 R
    rR: float = 0.3
    mR: float = 2.0
    IRxx: float = 0.0603
    IRyy: float = 0.12

    # 뒷 차체 + 탑승자 B
    xB: float = 0.3
    zB: float = -0.9
    mB: float = 85.0
    IBxx: float = 9.2
    IByy: float = 11.0
    IBzz: float = 2.8
    IBxz: float = 2.4

    # 핸들 + 포크 H
    xH: float = 0.9
    zH: float = -0.7
    mH: float = 4.0
    IHxx: float = 0.05892
    IHyy: float = 0.06
    IHzz: float = 0.00708
    IHxz: float = -0.00756

    # 앞바퀴 F
    rF: float = 0.35
    mF: float = 3.0
    IFxx: float = 0.1405
    IFyy: float = 0.28


@dataclass(frozen=True)
class WhippleMatrices:
    """선형 Whipple 모델의 계수 행렬. 모두 shape (2, 2), float64.

    행 순서는 방정식 [roll, steer], 열 순서는 좌표 [φ, δ]다.
    """

    M: np.ndarray  # 질량 행렬 [kg·m²]
    C1: np.ndarray  # v에 곱해지는 감쇠형 행렬 [kg·m²/s · s/m]
    K0: np.ndarray  # g에 곱해지는 강성 행렬 [kg·m]
    K2: np.ndarray  # v²에 곱해지는 강성 행렬 [kg]
    g: float = field(default=9.81)
    C_ext: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))  # 속도 무관 감쇠 [N·m·s/rad]
    K_ext: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))  # 속도 무관 강성 [N·m/rad]


def with_steer_pd(mats: WhippleMatrices, kp: float, kd: float) -> WhippleMatrices:
    """조향축에 목표 δ* = 0인 PD를 건 모델: T_δ = −kp·δ − kd·δ̇ 를 좌변으로 옮겨 강성·감쇠에 더한다.

    kp [N·m/rad], kd [N·m·s/rad]. kp = kd = 0이면 원래 모델(자유 조향, T_δ = 0)과 같다.
    kp → ∞이면 조향이 고정되어 roll만 남는 역진자가 된다: λ → ±√(−g·K0[0,0] / M[0,0]) (속도와 무관).
    """
    return replace(mats, C_ext=mats.C_ext + np.diag([0.0, kd]), K_ext=mats.K_ext + np.diag([0.0, kp]))


def whipple_matrices(p: BenchmarkParams | None = None) -> WhippleMatrices:
    """파라미터로부터 M, C1, K0, K2를 계산한다 (Meijaard 2007 Appendix A의 식을 그대로 따름)."""
    p = p or BenchmarkParams()
    sl, cl = np.sin(p.lam), np.cos(p.lam)

    # 바퀴는 축대칭이라 xx = zz 관성
    IRzz, IFzz = p.IRxx, p.IFxx

    # 자전거 전체 T
    mT = p.mR + p.mB + p.mH + p.mF
    xT = (p.xB * p.mB + p.xH * p.mH + p.w * p.mF) / mT
    zT = (-p.rR * p.mR + p.zB * p.mB + p.zH * p.mH - p.rF * p.mF) / mT
    ITxx = (p.IRxx + p.IBxx + p.IHxx + p.IFxx
            + p.mR * p.rR**2 + p.mB * p.zB**2 + p.mH * p.zH**2 + p.mF * p.rF**2)
    ITxz = p.IBxz + p.IHxz - p.mB * p.xB * p.zB - p.mH * p.xH * p.zH + p.mF * p.w * p.rF
    ITzz = (IRzz + p.IBzz + p.IHzz + IFzz
            + p.mB * p.xB**2 + p.mH * p.xH**2 + p.mF * p.w**2)

    # 앞 조립체 A = H + F (조향축을 따라 함께 회전하는 부분)
    mA = p.mH + p.mF
    xA = (p.xH * p.mH + p.w * p.mF) / mA
    zA = (p.zH * p.mH - p.rF * p.mF) / mA
    IAxx = p.IHxx + p.IFxx + p.mH * (p.zH - zA) ** 2 + p.mF * (p.rF + zA) ** 2
    IAxz = p.IHxz - p.mH * (p.xH - xA) * (p.zH - zA) + p.mF * (p.w - xA) * (p.rF + zA)
    IAzz = p.IHzz + IFzz + p.mH * (p.xH - xA) ** 2 + p.mF * (p.w - xA) ** 2

    # 앞 조립체 질량중심이 조향축 앞쪽으로 떨어진 수직 거리
    uA = (xA - p.w - p.c) * cl - zA * sl
    # 조향축 λ 기준 관성 모멘트와 곱관성
    IAll = mA * uA**2 + IAxx * sl**2 + 2.0 * IAxz * sl * cl + IAzz * cl**2
    IAlx = -mA * uA * zA + IAxx * sl + IAxz * cl
    IAlz = mA * uA * xA + IAxz * sl + IAzz * cl

    mu = p.c / p.w * cl  # trail 비율
    SR, SF = p.IRyy / p.rR, p.IFyy / p.rF  # 바퀴 자이로 계수
    ST = SR + SF
    SA = mA * uA + mu * mT * xT

    M = np.array([
        [ITxx, IAlx + mu * ITxz],
        [IAlx + mu * ITxz, IAll + 2.0 * mu * IAlz + mu**2 * ITzz],
    ])
    K0 = np.array([
        [mT * zT, -SA],
        [-SA, -SA * sl],
    ])
    K2 = np.array([
        [0.0, (ST - mT * zT) / p.w * cl],
        [0.0, (SA + SF * sl) / p.w * cl],
    ])
    C1 = np.array([
        [0.0, mu * ST + SF * cl + ITxz / p.w * cl - mu * mT * zT],
        [-(mu * ST + SF * cl), IAlz / p.w * cl + mu * (SA + ITzz / p.w * cl)],
    ])
    return WhippleMatrices(M=M, C1=C1, K0=K0, K2=K2, g=p.g)


def state_space(mats: WhippleMatrices, v: float) -> tuple[np.ndarray, np.ndarray]:
    """속도 v에서의 연속시간 상태공간 행렬.

    Returns:
        A: (4, 4) float64.  ẋ = A x + B f,  x = [φ, δ, φ̇, δ̇]
        B: (4, 2) float64.  열 순서 [T_φ, T_δ]. 조향 토크만 쓰려면 B[:, 1:2].
    """
    Minv = np.linalg.inv(mats.M)
    K = mats.g * mats.K0 + v**2 * mats.K2 + mats.K_ext
    A = np.zeros((4, 4))
    A[:2, 2:] = np.eye(2)
    A[2:, :2] = -Minv @ K
    A[2:, 2:] = -Minv @ (v * mats.C1 + mats.C_ext)
    B = np.zeros((4, 2))
    B[2:, :] = Minv
    return A, B


def discretize_zoh(A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-order hold 이산화: 입력을 dt 동안 일정하게 유지할 때의 정확한 이산 시스템.

        x[k+1] = Ad x[k] + Bd u[k]
        Ad = e^{A dt},  Bd = ∫_0^dt e^{A s} ds · B

    선형 시스템이라 적분 오차가 없다. 증강 행렬 [[A, B], [0, 0]]의 행렬지수로 한 번에 구한다.

    Args:
        A: (n, n), B: (n, m), dt [s]
    Returns:
        Ad: (n, n), Bd: (n, m)  float64
    """
    n, m = B.shape
    aug = np.zeros((n + m, n + m))
    aug[:n, :n] = A
    aug[:n, n:] = B
    E = expm(aug * dt)
    return E[:n, :n], E[:n, n:]


def discrete_state_space(mats: WhippleMatrices, v: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """속도 v, 제어 주기 dt에서의 ZOH 이산 시스템. Ad: (4, 4), Bd: (4, 2), 열 순서 [T_φ, T_δ]."""
    return discretize_zoh(*state_space(mats, v), dt)


def eigenvalues(mats: WhippleMatrices, v: float) -> np.ndarray:
    """속도 v에서 자유 주행(f = 0) 시스템의 고유값 4개. shape (4,), complex128."""
    A, _ = state_space(mats, v)
    return np.linalg.eigvals(A)


def max_real_eig(mats: WhippleMatrices, v: float) -> float:
    """고유값 실수부의 최댓값. 음수이면 손을 놓아도 스스로 서는 속도다."""
    return float(np.max(eigenvalues(mats, v).real))


def self_stable_range(
    mats: WhippleMatrices,
    weave_bracket: tuple[float, float] = (3.0, 5.0),
    capsize_bracket: tuple[float, float] = (5.0, 8.0),
) -> tuple[float, float]:
    """자기안정 속도 구간 (v_weave, v_capsize) [m/s].

    - v_weave: 진동형 weave 모드의 실수부가 0을 지나 음수가 되는 속도 (이보다 느리면 좌우로 흔들리며 커짐)
    - v_capsize: 실수 capsize 모드가 0을 지나 양수가 되는 속도 (이보다 빠르면 천천히 한쪽으로 넘어감)

    bracket 안에서 max Re(λ)의 부호가 바뀌는 지점을 brentq로 찾는다. bracket은 benchmark 기준값이다.
    """
    f = lambda v: max_real_eig(mats, v)  # noqa: E731
    v_w = brentq(f, *weave_bracket, xtol=1e-13)
    v_c = brentq(f, *capsize_bracket, xtol=1e-13)
    return v_w, v_c
