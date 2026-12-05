"""3단계 student 센서: 시뮬레이터 상태 → IMU(자이로·가속도계)·조향 엔코더·바퀴 엔코더 값, 잡음, 이력. torch, env 배치.

좌표 (asset 공통 z-up)
    월드: x·y 수평, z 위.  뒷 차체(rear_frame) body 축: 기준 자세(직립, 조향 0)에서 x 전방, y 왼쪽, z 위. 원점 = 뒷바퀴 중심.
    IMU는 뒷 차체에 고정, 센서 축 = body 축. 장착 위치 r_b (3,) [m] body 좌표 (= asset 좌표 장착점 − 뒷바퀴 중심).
    쿼터니언 (x, y, z, w) (Isaac Lab 3.0, Newton 규약). R = body → 월드 회전.

센서 식 (Δ = 정책 주기)
    자이로      ω_b = Rᵀ ω_w  [rad/s]. 뒷 차체 자세를 Rz(ψ) Rx(φ) (pitch ≈ 0)로 두면 ω_b = (φ̇, ψ̇ sin φ, ψ̇ cos φ)
                → x = roll rate (φ̇ > 0 = 오른쪽으로 넘어지는 쪽, Meijaard 부호), z ≈ yaw rate (왼쪽 +)
                → tan φ = ω_y / ω_z (|ψ̇|가 충분할 때). 직진(ψ̇ ≈ 0)에서는 이 비로 φ를 알 수 없다
    가속도계    f_b = Rᵀ (a_p − g_w)  [m/s²], g_w = (0, 0, −g). 정지 직립이면 (0, 0, +g)
                a_p = 정책 주기 동안 센서 점의 평균 가속도 (v_p(t) − v_p(t − Δ)) / Δ,  v_p = v_o + ω_w × (R r_b)
                (실제 IMU의 저역 통과 출력을 정책 주기로 읽는 것에 해당. 물리 step 안의 접촉 충격이 빠지고,
                 Isaac·MuJoCo에서 같은 식으로 계산된다. 엔진 IMU의 순간값과의 차이는 검증 스크립트가 잰다)
                정상 선회에서는 원심 가속도가 기울기를 상쇄해 f_b ≈ (0, 0, g / cos φ): 가속도계로는 기울기가 거의 안 보인다
    조향 엔코더 δ (양자화 + 잡음) [rad], δ̇ = (δ(t) − δ(t − Δ)) / Δ (엔코더 차분)
    바퀴 엔코더 v_w = r_R ω_hub (뒷바퀴) + 잡음 [m/s]
잡음: 자이로·가속도계·엔코더 백색 잡음 + 자이로·가속도계 바이어스(에피소드마다 축별 U[−b, b], 켜고 끔).

읽기 결과 (N, 9) float: [ω_b (3), f_b (3), δ, δ̇, v_w]. 이력은 History가 쌓는다.

진동 (Vibration, 선택. 3단계 5번 평가와 진동 DR 재학습용): 강체 운동에 없는 프레임 진동을 IMU 값에만 더한다 (몸체는 움직이지 않음)
    노면     대역 제한 잡음 = 무작위 주파수·위상 사인파 K개의 합 (에피소드마다 뽑음), RMS ∝ (v / v_ref)^p
    바퀴     뒷바퀴 회전 각 α의 배수 고조파 sin(h α + θ) (타이어·림 불균일). 50 Hz 평균으로 걸러지지 않는 저주파 (4.5 m/s에서 약 2 Hz)
    충격     거리당 비율로 생기는 감쇠 사인 펄스 (맨홀·턱). 크기 ∝ (v / v_ref)^p
    IMU 출력률(odr_hz)로 정책 주기 안의 M개 시점에서 값을 만든 뒤 filter에 따라 읽는다
        average  M개 평균 (= 센서 모듈의 강체 가속도와 같은 정책 주기 평균. 학습 때와 같은 처리)
        instant  마지막 시점 하나 (평균 없이 최신 샘플만 읽는 경우. 높은 주파수가 그대로 섞임)
    진폭·대역은 가정 값이다 (configs/stage3/sensors.yaml vibration 절 주석). 실제 값은 IMU를 달고 재서 바꿔야 한다
    진동 DR (학습용): level_range = (lo, hi)를 주면 env마다 reset 때 진폭 배율 U[lo, hi]를 뽑아 모든 성분에 곱한다
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from bicycle_il.sim.state_torch import quat_xyzw_to_matrix

G = 9.81
SENSOR_NAMES = ("gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z", "steer", "steer_rate", "wheel_speed")
SENSOR_DIM = len(SENSOR_NAMES)


def body_vector(quat_xyzw: torch.Tensor, vec_world: torch.Tensor) -> torch.Tensor:
    """월드 벡터 (N, 3) → body 좌표 (N, 3): Rᵀ v."""
    R = quat_xyzw_to_matrix(quat_xyzw)
    return torch.einsum("nji,nj->ni", R, vec_world)


def gyro(quat_xyzw: torch.Tensor, omega_world: torch.Tensor) -> torch.Tensor:
    """자이로 (N, 3) [rad/s] = Rᵀ ω_w."""
    return body_vector(quat_xyzw, omega_world)


def point_velocity(quat_xyzw: torch.Tensor, lin_vel_origin_world: torch.Tensor, omega_world: torch.Tensor,
                   r_body: torch.Tensor) -> torch.Tensor:
    """body 고정점 r_b (3,)의 월드 속도 (N, 3) = v_o + ω_w × (R r_b). v_o: body 원점(뒷바퀴 중심) 속도."""
    R = quat_xyzw_to_matrix(quat_xyzw)
    r_w = torch.einsum("nij,j->ni", R, r_body.to(R))
    return lin_vel_origin_world + torch.cross(omega_world, r_w, dim=-1)


def specific_force(quat_xyzw: torch.Tensor, accel_world: torch.Tensor, g: float = G) -> torch.Tensor:
    """가속도계 (N, 3) [m/s²] = Rᵀ (a − g_w), g_w = (0, 0, −g)."""
    gw = torch.zeros_like(accel_world)
    gw[:, 2] = -g
    return body_vector(quat_xyzw, accel_world - gw)


@dataclass(frozen=True)
class SensorSpec:
    mount_body_m: tuple[float, float, float]  # IMU 위치 r_b, body 좌표 [m]
    dt: float  # 정책 주기 Δ [s]
    gyro_noise: float = 0.0  # 백색 잡음 표준편차 [rad/s] (샘플당)
    gyro_bias: float = 0.0  # 바이어스 범위 b [rad/s] (에피소드마다 축별 U[−b, b])
    accel_noise: float = 0.0  # [m/s²]
    accel_bias: float = 0.0  # [m/s²]
    steer_resolution: float = 0.0  # 엔코더 양자화 간격 [rad] (0 = 끔)
    steer_noise: float = 0.0  # [rad]
    wheel_speed_noise: float = 0.0  # [m/s]
    g: float = G

    @classmethod
    def from_config(cls, cfg: dict, dt: float, rear_hub: tuple[float, float, float],
                    noise: bool = True, bias: bool = True) -> "SensorSpec":
        """configs/stage3/sensors.yaml의 sensors 절 → spec. 장착점은 asset 좌표(원점 뒷바퀴 접지점)로 받아 body 좌표로 바꾼다.

        noise=False면 백색 잡음·양자화를, bias=False면 바이어스를 끈다(검증·진단용).
        """
        mount = tuple(float(a) - float(b) for a, b in zip(cfg["mount_asset_m"], rear_hub))
        nz, deg = cfg["noise"], math.pi / 180.0
        on = 1.0 if noise else 0.0
        return cls(mount, dt,
                   gyro_noise=on * nz["gyro_deg_s"] * deg, gyro_bias=(nz["gyro_bias_deg_s"] * deg if bias else 0.0),
                   accel_noise=on * nz["accel_m_s2"], accel_bias=(nz["accel_bias_m_s2"] if bias else 0.0),
                   steer_resolution=on * nz["steer_resolution_deg"] * deg, steer_noise=on * nz["steer_deg"] * deg,
                   wheel_speed_noise=on * nz["wheel_speed_m_s"], g=float(cfg.get("gravity", G)))


class SensorModel:
    """env N개의 센서. reset(ids, 상태)로 이전 값과 바이어스를 정하고, 정책 step마다 read(상태)를 부른다.

    상태 인자: quat_xyzw (N, 4), lin_vel_origin_world (N, 3) (뒷바퀴 중심 = body 원점), omega_world (N, 3),
    steer (N,) [rad], rear_hub_rate (N,) [rad/s]. reset에는 해당 env의 행만 준다.
    generator: 잡음 재현용 (None이면 torch 전역 난수, device가 cuda면 cuda generator를 줘야 함).
    """

    def __init__(self, spec: SensorSpec, n: int, wheel_radius: float, device="cpu", dtype=torch.float32,
                 generator: torch.Generator | None = None, vibration: "VibrationSpec | None" = None,
                 vibration_levels: tuple[float, float] | None = None):
        """vibration: 프레임 진동 (None이면 없음). vibration_levels: 진동 DR 배율 범위 (None이면 배율 1 고정)."""
        self.spec, self.n, self.r = spec, n, wheel_radius
        self.kw = dict(device=device, dtype=dtype)
        self.gen = generator
        self.vib = (Vibration(vibration, n, spec.dt, device, dtype, generator, level_range=vibration_levels)
                    if vibration is not None else None)
        self.r_b = torch.tensor(spec.mount_body_m, **self.kw)
        self.prev_vp = torch.zeros(n, 3, **self.kw)
        self.prev_steer = torch.zeros(n, **self.kw)
        self.gyro_bias = torch.zeros(n, 3, **self.kw)
        self.accel_bias = torch.zeros(n, 3, **self.kw)

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen, **self.kw)

    def _randn(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, generator=self.gen, **self.kw)

    def reset(self, ids: torch.Tensor, quat_xyzw: torch.Tensor, lin_vel_origin_world: torch.Tensor,
              omega_world: torch.Tensor, steer: torch.Tensor) -> None:
        """env ids의 이전 값(센서 점 속도, 조향각)을 현재 상태로 두고 바이어스를 새로 뽑는다. 첫 read의 가속도 = 중력만."""
        k = len(ids)
        self.prev_vp[ids] = point_velocity(quat_xyzw, lin_vel_origin_world, omega_world, self.r_b)
        self.prev_steer[ids] = self._encode_steer(steer)
        s = self.spec
        self.gyro_bias[ids] = (2 * self._rand(k, 3) - 1) * s.gyro_bias
        self.accel_bias[ids] = (2 * self._rand(k, 3) - 1) * s.accel_bias
        if self.vib is not None:
            self.vib.reset(ids)

    def _encode_steer(self, steer: torch.Tensor) -> torch.Tensor:
        s = self.spec
        out = steer + s.steer_noise * self._randn(len(steer)) if s.steer_noise > 0 else steer.clone()
        if s.steer_resolution > 0:
            out = torch.round(out / s.steer_resolution) * s.steer_resolution
        return out

    def read(self, quat_xyzw: torch.Tensor, lin_vel_origin_world: torch.Tensor, omega_world: torch.Tensor,
             steer: torch.Tensor, rear_hub_rate: torch.Tensor) -> torch.Tensor:
        """정책 step 하나의 센서값 (N, 9) [ω_b, f_b, δ, δ̇, v_w]. 이전 값을 갱신한다."""
        s, n = self.spec, len(steer)
        w = gyro(quat_xyzw, omega_world) + self.gyro_bias
        vp = point_velocity(quat_xyzw, lin_vel_origin_world, omega_world, self.r_b)
        f = specific_force(quat_xyzw, (vp - self.prev_vp) / s.dt, s.g) + self.accel_bias
        if self.vib is not None:
            dv = self.vib.read(rear_hub_rate, self.r)
            w, f = w + dv[:, 0:3], f + dv[:, 3:6]
        if s.gyro_noise > 0:
            w = w + s.gyro_noise * self._randn(n, 3)
        if s.accel_noise > 0:
            f = f + s.accel_noise * self._randn(n, 3)
        d = self._encode_steer(steer)
        d_rate = (d - self.prev_steer) / s.dt
        vw = self.r * rear_hub_rate
        if s.wheel_speed_noise > 0:
            vw = vw + s.wheel_speed_noise * self._randn(n)
        self.prev_vp, self.prev_steer = vp, d
        return torch.cat([w, f, d[:, None], d_rate[:, None], vw[:, None]], dim=-1)


@dataclass(frozen=True)
class VibrationSpec:
    """프레임 진동 (IMU 장착점). 축 순서 (x, y, z) body. 진폭은 기준 속도 speed_ref에서의 값, 0이면 그 성분 없음.

    road_*_rms: 노면 진동 RMS (정책 주기 평균 전) [m/s², rad/s]. road_band_hz 안에서 균일하게 뽑은 사인파 road_components개
    wheel_accel_amp: 바퀴 회전 고조파 진폭 [m/s²], wheel_harmonics의 배수마다 같은 진폭
    bump_*_peak: 충격 펄스 최대 크기, bump_rate_per_m: 1 m당 충격 수 (Poisson), 펄스 exp(−τ/decay) sin(2π f τ)
    """

    odr_hz: float = 1000.0  # IMU 출력률 → 정책 주기 안 시점 수 M = round(dt · odr)
    filter: str = "average"  # average | instant
    speed_ref_m_s: float = 4.5
    speed_exponent: float = 1.0
    road_accel_rms: tuple[float, float, float] = (0.0, 0.0, 0.0)
    road_gyro_rms: tuple[float, float, float] = (0.0, 0.0, 0.0)
    road_band_hz: tuple[float, float] = (5.0, 60.0)
    road_components: int = 12
    wheel_accel_amp: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wheel_harmonics: tuple[int, ...] = (1, 2)
    bump_rate_per_m: float = 0.0
    bump_accel_peak: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bump_gyro_peak: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bump_freq_hz: float = 15.0
    bump_decay_s: float = 0.05

    @classmethod
    def from_config(cls, cfg: dict, scale: float = 1.0, filter: str | None = None) -> "VibrationSpec | None":
        """configs/stage3/sensors.yaml의 vibration 절 → spec. 진폭(·충격 비율 아님)에 scale을 곱한다. scale 0이면 None (진동 없음).

        각속도는 °/s로 받는다."""
        if scale <= 0:
            return None
        deg = math.pi / 180.0
        v3 = lambda key, k=1.0: tuple(float(a) * scale * k for a in cfg.get(key, (0.0, 0.0, 0.0)))  # noqa: E731
        spec = cls(odr_hz=float(cfg.get("odr_hz", 1000.0)), filter=filter or cfg.get("filter", "average"),
                   speed_ref_m_s=float(cfg.get("speed_ref_m_s", 4.5)), speed_exponent=float(cfg.get("speed_exponent", 1.0)),
                   road_accel_rms=v3("road_accel_rms_m_s2"), road_gyro_rms=v3("road_gyro_rms_deg_s", deg),
                   road_band_hz=tuple(float(a) for a in cfg.get("road_band_hz", (5.0, 60.0))),
                   road_components=int(cfg.get("road_components", 12)),
                   wheel_accel_amp=v3("wheel_accel_amp_m_s2"), wheel_harmonics=tuple(int(h) for h in cfg.get("wheel_harmonics", (1, 2))),
                   bump_rate_per_m=float(cfg.get("bump_rate_per_m", 0.0)), bump_accel_peak=v3("bump_accel_peak_m_s2"),
                   bump_gyro_peak=v3("bump_gyro_peak_deg_s", deg), bump_freq_hz=float(cfg.get("bump_freq_hz", 15.0)),
                   bump_decay_s=float(cfg.get("bump_decay_s", 0.05)))
        if spec.filter not in ("average", "instant"):
            raise ValueError(f"vibration filter는 average | instant: {spec.filter}")
        return spec


class Vibration:
    """env N개의 프레임 진동. reset(ids)로 주파수·위상을 새로 뽑고, 정책 step마다 read(뒷바퀴 각속도)로 (N, 6) [자이로 3, 가속도 3]을 낸다.

    시간: env마다 reset 뒤 경과 시간 t. read는 구간 (t, t + dt]의 M개 시점 t + (j + 1) dt / M 값을 만들고 filter로 줄인다.
    속도 v = r |ω_hub| (참값)는 구간 안에서 일정, 바퀴 각 α는 구간 안에서 선형으로 늘어난다.
    """

    def __init__(self, spec: VibrationSpec, n: int, dt: float, device="cpu", dtype=torch.float32,
                 generator: torch.Generator | None = None, level_range: tuple[float, float] | None = None):
        """level_range: 진동 DR. reset 때 env마다 진폭 배율 U[lo, hi]를 뽑는다 (None이면 1 고정)."""
        self.spec, self.n, self.dt = spec, n, dt
        self.level_range = None if level_range is None else (float(level_range[0]), float(level_range[1]))
        self.kw = dict(device=device, dtype=dtype)
        self.gen = generator
        self.m = max(1, int(round(dt * spec.odr_hz)))
        self.frac = (torch.arange(self.m, **self.kw) + 1) / self.m  # (M,) 구간 안 시점 비율
        k, nh = spec.road_components, len(spec.wheel_harmonics)
        amp = torch.tensor(spec.road_gyro_rms + spec.road_accel_rms, **self.kw)  # (6,) RMS
        self.road_amp = amp * math.sqrt(2.0 / k)  # 사인파 K개 합의 RMS = A √(K/2)
        self.wheel_amp = torch.tensor((0.0, 0.0, 0.0) + spec.wheel_accel_amp, **self.kw)  # (6,), 자이로 쪽 없음
        self.bump_amp = torch.tensor(spec.bump_gyro_peak + spec.bump_accel_peak, **self.kw)  # (6,)
        self.harm = torch.tensor(spec.wheel_harmonics, **self.kw)  # (H,)
        self.t = torch.zeros(n, **self.kw)
        self.alpha = torch.zeros(n, **self.kw)
        self.freq = torch.zeros(n, 6, k, **self.kw)
        self.phase = torch.zeros(n, 6, k, **self.kw)
        self.wheel_phase = torch.zeros(n, 6, nh, **self.kw)
        self.bump_t0 = torch.full((n,), -1e9, **self.kw)  # 마지막 충격 시작 시각 (없으면 아주 먼 과거)
        self.bump_sign = torch.zeros(n, 6, **self.kw)
        self.bump_scale = torch.zeros(n, **self.kw)
        self.level = torch.ones(n, **self.kw)  # env별 진폭 배율 (진동 DR)

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen, **self.kw)

    def reset(self, ids: torch.Tensor) -> None:
        k, s = len(ids), self.spec
        lo, hi = s.road_band_hz
        nk, nh = self.freq.shape[2], self.wheel_phase.shape[2]
        self.t[ids] = 0.0
        self.alpha[ids] = 0.0
        self.freq[ids] = lo + (hi - lo) * self._rand(k, 6, nk)
        self.phase[ids] = 2 * math.pi * self._rand(k, 6, nk)
        self.wheel_phase[ids] = 2 * math.pi * self._rand(k, 6, nh)
        self.bump_t0[ids] = -1e9
        self.bump_sign[ids] = 0.0
        self.bump_scale[ids] = 0.0
        if self.level_range is not None:  # 다른 난수 뒤에 뽑는다 (DR 없는 평가의 난수 순서는 그대로)
            lo, hi = self.level_range
            self.level[ids] = lo + (hi - lo) * self._rand(k)

    def read(self, rear_hub_rate: torch.Tensor, wheel_radius: float) -> torch.Tensor:
        """rear_hub_rate (N,) [rad/s] → (N, 6) [ω (3) rad/s, f (3) m/s²] 진동 (filter 적용 뒤). 시간·바퀴 각을 dt만큼 진행한다."""
        s, n, dt = self.spec, self.n, self.dt
        v = wheel_radius * rear_hub_rate.abs()
        gain = self.level * (v / s.speed_ref_m_s).clamp(min=0.0) ** s.speed_exponent  # (N,) 배율 × 속도 비
        tt = self.t[:, None] + dt * self.frac[None]  # (N, M) 구간 안 시점
        # 노면: Σ_k A sin(2π f_k t + θ_k)
        arg = 2 * math.pi * self.freq[:, None] * tt[:, :, None, None] + self.phase[:, None]  # (N, M, 6, K)
        out = self.road_amp * torch.sin(arg).sum(-1)  # (N, M, 6)
        # 바퀴: Σ_h A sin(h α + θ_h), α는 구간 안에서 선형
        alpha = self.alpha[:, None] + rear_hub_rate[:, None] * dt * self.frac[None]  # (N, M)
        harg = self.harm * alpha[:, :, None, None] + self.wheel_phase[:, None]  # (N, M, 6, H)
        out = gain[:, None, None] * (out + self.wheel_amp * torch.sin(harg).sum(-1))
        # 충격: 이 구간에 새로 생기면(확률 1 − exp(−rate · v · dt)) 시작 시각·방향·크기(그때 속도)를 뽑는다. 겹치면 새 것이 덮는다
        if s.bump_rate_per_m > 0:
            new = self._rand(n) < 1.0 - torch.exp(-s.bump_rate_per_m * v * dt)
            if bool(new.any()):
                ids = torch.nonzero(new).squeeze(-1)
                self.bump_t0[ids] = self.t[ids] + dt * self._rand(len(ids))
                self.bump_sign[ids] = torch.where(self._rand(len(ids), 6) < 0.5, -1.0, 1.0).to(**self.kw)
                self.bump_scale[ids] = gain[ids]
            tau = (tt - self.bump_t0[:, None]).clamp(min=0.0)  # (N, M), 시작 전은 0 → sin 0 = 0
            pulse = torch.exp(-tau / s.bump_decay_s) * torch.sin(2 * math.pi * s.bump_freq_hz * tau)
            out = out + (self.bump_scale[:, None] * self.bump_sign * self.bump_amp)[:, None] * pulse[:, :, None]
        self.t = self.t + dt
        self.alpha = torch.remainder(alpha[:, -1], 2 * math.pi)
        return out.mean(1) if s.filter == "average" else out[:, -1]


class History:
    """최근 H개 관측 (N, H, D) (오래된 것 → 최신). reset한 env는 현재 값으로 채운다 (과거가 없을 때 0보다 자연스러움)."""

    def __init__(self, n: int, h: int, d: int, device="cpu", dtype=torch.float32):
        self.buf = torch.zeros(n, h, d, device=device, dtype=dtype)

    def reset(self, ids: torch.Tensor, x: torch.Tensor) -> None:
        """x: (len(ids), D)."""
        self.buf[ids] = x[:, None, :].expand(-1, self.buf.shape[1], -1)

    def push(self, x: torch.Tensor) -> torch.Tensor:
        """x (N, D)를 최신으로 넣고 (N, H, D)를 돌려준다."""
        self.buf = torch.cat([self.buf[:, 1:], x[:, None]], dim=1)
        return self.buf

    def flat(self) -> torch.Tensor:
        return self.buf.reshape(self.buf.shape[0], -1)
