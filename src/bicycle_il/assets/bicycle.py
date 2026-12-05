"""자전거 3D asset 정의: Meijaard 2007 benchmark 파라미터 → 강체 4개 + 관절 3개, 그리고 MJCF 생성.

좌표 (asset 공통, MuJoCo와 Isaac이 쓰는 z-up)
    x 전방, y 왼쪽, z 위 (오른손). 원점은 기준 자세(직립, 조향 0)에서 뒷바퀴 접지점.
    Meijaard 좌표(x 전방, y 오른쪽, z 아래)에서 x축 기준 180° 회전한 것이다:
        위치   (x, y, z) → (x, −y, −z)
        관성   I' = R I Rᵀ,  R = diag(1, −1, −1)  → xz 곱관성의 부호가 바뀐다
    Meijaard의 I_xz는 표준 텐서 성분(−∫xz dm)이다. 0-1 코드의 평행축 항이 −m·x·z인 것으로 확인했다.

부호 규약 (Meijaard와 같게 맞춤)
    φ > 0  오른쪽으로 기울어짐. 뒷 차체가 전방(x)축 기준 양의 방향으로 회전한 것과 같다.
    δ > 0  오른쪽 조향. 조향 관절 축을 '아래를 향하는' 조향축 방향 (sin λ, 0, −cos λ)으로 둔다.
    바퀴 관절 축은 +y(왼쪽). 전진할 때 바퀴 각속도는 +v/r이다.

강체 트리
    rear_frame (자유 관절. benchmark에서는 탑승자 포함)
    ├─ rear_wheel  (rear_hub 관절, y축)
    └─ front_frame (steer 관절, 조향축)
       └─ front_wheel (front_hub 관절, y축)

바퀴 접촉: 이론은 미끄러지지 않는 칼날 바퀴(점 접촉)다. 형상을 두 가지 중에 고른다.
    ellipsoid (기본): 반축 (r, b, r)인 얇은 타원체. 단면 끝이 둥글어서, 기울기 φ에서 접촉점이 중심면에서
        약 (b²/r)·φ만 옆으로 간다. 이 이동이 기울기에 비례하고 아주 작아 칼날 바퀴에 가깝다.
    cylinder: 반폭 b인 원기둥. 조금만 기울어도 접촉점이 모서리(옆으로 b)로 튄다.
        앞바퀴 하중 × b만큼의 조향 토크가 기울기와 무관하게 생겨서, b = 5 mm면 1° 기울기의 중력 조향 토크보다 크고
        방향도 반대다(2026-11-14 MuJoCo 확인). 접촉 모델이 자기안정성을 바꾸는 예로 남겨 둔다.
마찰, 접촉 강성, no-slip 반복 횟수도 손잡이로 둔다. 비틀림 마찰이 없도록 condim=3(미끄럼 마찰만)을 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from bicycle_il.dynamics.whipple import BenchmarkParams

_R = np.diag([1.0, -1.0, -1.0])  # Meijaard → z-up


def _pos(x: float, y: float, z_meijaard: float) -> np.ndarray:
    """Meijaard 좌표의 점을 z-up으로."""
    return _R @ np.array([x, y, z_meijaard], dtype=float)


def _inertia(ixx: float, iyy: float, izz: float, ixz: float) -> np.ndarray:
    """Meijaard 좌표의 관성 텐서(질량중심 기준)를 z-up으로."""
    meij = np.array([[ixx, 0.0, ixz], [0.0, iyy, 0.0], [ixz, 0.0, izz]])
    return _R @ meij @ _R.T


def _physical_iyy(name: str, ixx: float, iyy: float, izz: float, ixz: float) -> tuple[float, str | None]:
    """강체 관성의 삼각부등식(주관성 A + B ≥ C)을 지키도록 Iyy만 고친다.

    y축은 대칭면의 법선이라 주축이다. xz 평면의 주관성 a, b에 대해 Iyy ≤ a + b여야 한다(평면 강체에서 등호).
    측정값이 이를 넘으면 상한으로 자른다. Iyy(피치 관성)는 선형 측방 동역학에 들어가지 않는다.
    """
    a, b = np.linalg.eigvalsh(np.array([[ixx, ixz], [ixz, izz]]))
    limit = a + b
    if iyy <= limit:
        return iyy, None
    fixed = limit * (1.0 - 1e-9)
    return fixed, f"{name}: Iyy {iyy:.6g} → {fixed:.6g} (삼각부등식 상한 a+b={limit:.6g}, {100 * (iyy / limit - 1):.2f}% 초과)"


@dataclass(frozen=True)
class Equipment:
    """강체에 고정한 장비(배터리, 모터, 컴퓨터 등). 점질량으로 본다(자체 관성 무시).

    위치는 기준 자세(직립, 조향 0)에서 뒷바퀴 접지점 기준이다. x 전방 [m], height 지면 위 높이 [m].
    """

    name: str
    body: str  # "B" 뒷 차체 | "H" 핸들·포크 (조향과 함께 돈다)
    mass: float  # [kg]
    x: float  # [m]
    height: float  # [m]


def add_equipment(p: BenchmarkParams, eq: Equipment) -> BenchmarkParams:
    """장비 점질량을 해당 강체에 합친 파라미터를 돌려준다 (Meijaard 좌표, z = −height).

    새 질량중심 기준으로 원래 강체와 점질량을 평행축 정리로 더한다. 텐서 성분 규약: I_xz = −Σ m·dx·dz.
    """
    if eq.body not in ("B", "H"):
        raise ValueError(f"장비를 붙일 수 있는 강체는 B, H다: {eq.body}")
    b = eq.body
    m0, x0, z0 = getattr(p, f"m{b}"), getattr(p, f"x{b}"), getattr(p, f"z{b}")
    m1, x1, z1 = eq.mass, eq.x, -eq.height
    m = m0 + m1
    xc, zc = (m0 * x0 + m1 * x1) / m, (m0 * z0 + m1 * z1) / m

    def parallel(mass, px, pz):  # (Ixx, Iyy, Izz, Ixz) 기여
        dx, dz = px - xc, pz - zc
        return np.array([mass * dz**2, mass * (dx**2 + dz**2), mass * dx**2, -mass * dx * dz])

    own = np.array([getattr(p, f"I{b}{k}") for k in ("xx", "yy", "zz", "xz")])
    ixx, iyy, izz, ixz = own + parallel(m0, x0, z0) + parallel(m1, x1, z1)
    return replace(p, **{f"m{b}": m, f"x{b}": xc, f"z{b}": zc,
                         f"I{b}xx": ixx, f"I{b}yy": iyy, f"I{b}zz": izz, f"I{b}xz": ixz})


@dataclass(frozen=True)
class Body:
    name: str
    mass: float  # [kg]
    com: np.ndarray  # (3,) 기준 자세의 질량중심, z-up 월드 [m]
    inertia: np.ndarray  # (3, 3) 질량중심 기준, 월드 축 [kg·m²]


@dataclass(frozen=True)
class BicycleAsset:
    params: BenchmarkParams
    rear_frame: Body
    rear_wheel: Body
    front_frame: Body
    front_wheel: Body
    rear_hub: np.ndarray  # (3,) 뒷바퀴 중심 [m]
    front_hub: np.ndarray  # (3,) 앞바퀴 중심 [m]
    steer_point: np.ndarray  # (3,) 조향축 위의 한 점 (앞바퀴 중심과 같은 높이) [m]
    steer_axis: np.ndarray  # (3,) 단위벡터, 아래 방향. 이 축 기준 양의 회전이 오른쪽 조향
    notes: tuple[str, ...] = ()  # 측정값을 물리적으로 맞추려고 고친 내역
    equipment: tuple[Equipment, ...] = ()  # 이미 params에 합쳐진 장비 (시각용 표시와 기록용)

    @property
    def bodies(self) -> list[Body]:
        return [self.rear_frame, self.rear_wheel, self.front_frame, self.front_wheel]

    @property
    def total_mass(self) -> float:
        return sum(b.mass for b in self.bodies)

    @property
    def com(self) -> np.ndarray:
        return sum(b.mass * b.com for b in self.bodies) / self.total_mass

    def composite_inertia(self, about: np.ndarray | None = None) -> np.ndarray:
        """기준 자세에서 전체를 한 강체로 본 관성 텐서 (about 점 기준, 기본은 원점=뒷바퀴 접지점)."""
        o = np.zeros(3) if about is None else np.asarray(about, float)
        total = np.zeros((3, 3))
        for b in self.bodies:
            d = b.com - o
            total += b.inertia + b.mass * (d @ d * np.eye(3) - np.outer(d, d))
        return total

    @property
    def front_load_fraction(self) -> float:
        """정지 상태에서 앞바퀴가 받는 하중 비율 = 질량중심의 x / wheelbase."""
        return float(self.com[0] / self.params.w)


REPO_ROOT = Path(__file__).resolve().parents[3]  # src/bicycle_il/assets/bicycle.py → 저장소 루트 (editable 설치 기준)


def _spec_path(spec: str) -> Path:
    """상대 경로는 실행 위치에서 먼저 찾고, 없으면 저장소 루트 기준으로 찾는다.

    설정 파일 안의 경로(예: 조합 YAML의 base)는 저장소 루트 기준으로 적는다. 학습 도구가 다른 폴더에서 실행돼도 열리게 한다.
    """
    p = Path(spec)
    return p if p.is_absolute() or p.exists() else REPO_ROOT / p


def load_bicycle(spec: str) -> tuple[BenchmarkParams, tuple[Equipment, ...]]:
    """자전거 정의를 읽는다. 장비는 params에 이미 합쳐서 돌려주고, 목록은 표시·기록용으로 따로 준다.

    spec
        "benchmark"                         Meijaard 2007 Table 1
        params YAML    {params: {...}}      같은 형식의 측정값
        부품 YAML      {geometry, bodies, wheels}   부품 목록으로 추정 (bicycle_il.assets.estimate)
        조합 YAML      {base: <spec>, equipment: [{name, body, mass, x, height}, ...]}
    상대 경로는 _spec_path 규칙으로 찾는다.
    """
    if spec == "benchmark":
        return BenchmarkParams(), ()
    with open(_spec_path(spec)) as f:
        d = yaml.safe_load(f)
    if "params" in d:
        return BenchmarkParams(**{k: float(v) for k, v in d["params"].items()}), ()
    if "bodies" in d:
        from bicycle_il.assets.estimate import estimate_params

        return estimate_params(d), ()
    p, eqs = load_bicycle(d["base"])
    new = tuple(Equipment(**e) for e in d.get("equipment", []))
    for e in new:
        p = add_equipment(p, e)
    return p, eqs + new


def load_params(spec: str) -> BenchmarkParams:
    """load_bicycle의 파라미터만 (장비 포함)."""
    return load_bicycle(spec)[0]


def benchmark_bicycle(p: BenchmarkParams | None = None, equipment: tuple[Equipment, ...] = ()) -> BicycleAsset:
    """Meijaard benchmark 형식의 파라미터로 asset을 만든다 (기본값은 Meijaard 2007 Table 1)."""
    p = p or BenchmarkParams()
    sl, cl = np.sin(p.lam), np.cos(p.lam)
    rear_hub = _pos(0.0, 0.0, -p.rR)
    front_hub = _pos(p.w, 0.0, -p.rF)
    # 조향축은 지면과 x = w + c에서 만나고(trail c), 위로 갈수록 뒤로 λ만큼 기운다
    steer_axis = np.array([sl, 0.0, -cl])  # 아래 방향
    ground = np.array([p.w + p.c, 0.0, 0.0])
    steer_point = ground - steer_axis * (p.rF / cl)  # 앞바퀴 중심 높이(z = rF)의 축 위 점

    notes = []

    def body(name, mass, com, ixx, iyy, izz, ixz):
        iyy, note = _physical_iyy(name, ixx, iyy, izz, ixz)
        if note:
            notes.append(note)
        return Body(name, mass, com, _inertia(ixx, iyy, izz, ixz))

    rear_frame = body("rear_frame", p.mB, _pos(p.xB, 0.0, p.zB), p.IBxx, p.IByy, p.IBzz, p.IBxz)
    rear_wheel = body("rear_wheel", p.mR, rear_hub.copy(), p.IRxx, p.IRyy, p.IRxx, 0.0)
    front_frame = body("front_frame", p.mH, _pos(p.xH, 0.0, p.zH), p.IHxx, p.IHyy, p.IHzz, p.IHxz)
    front_wheel = body("front_wheel", p.mF, front_hub.copy(), p.IFxx, p.IFyy, p.IFxx, 0.0)
    return BicycleAsset(p, rear_frame, rear_wheel, front_frame, front_wheel,
                        rear_hub, front_hub, steer_point, steer_axis, tuple(notes), tuple(equipment))


# ---------------------------------------------------------------- MJCF

@dataclass(frozen=True)
class MjcfOptions:
    timestep: float = 0.001  # [s]
    integrator: str = "RK4"
    wheel_shape: str = "ellipsoid"  # "ellipsoid" | "cylinder" | "mesh" (얇은 타원체 표면 점의 볼록 mesh)
    wheel_half_width: float = 0.01  # 바퀴 반폭 b [m] (타원체 옆 반축, 원기둥 반폭, mesh 타원체의 옆 반축)
    mesh_segments: int = 64  # mesh 바퀴: 원 둘레 분할 수. 바퀴가 이 수의 다각형이 된다
    mesh_rings: int = 5  # mesh 바퀴: 폭 방향 단면 고리 수 (양 끝 극점 포함)
    friction: float = 2.0  # 미끄럼 마찰계수 (바퀴·지면)
    solref: tuple[float, float] = (0.002, 1.0)  # 접촉 시간상수 [s], 감쇠비
    solimp: tuple[float, ...] = (0.95, 0.99, 0.001, 0.5, 2.0)
    noslip_iterations: int = 0  # >0이면 MuJoCo noslip solver로 미끄럼을 줄인다
    rear_drive_kv: float = 200.0  # 뒷바퀴 속도 actuator 이득 [N·m·s/rad]
    show_visual: bool = True  # 충돌 없는 시각용 geom (질량중심·장비 표시)
    visual_style: str = ""  # 데모용 겉모양 스타일 YAML 경로(bicycle_il.assets.visual). 주면 위 표시 대신 쓰고 물리 바퀴는 투명
    visual_rgba: tuple = ()  # 겉모양 프레임 색 (r, g, b[, a])

    @classmethod
    def from_config(cls, d: dict) -> "MjcfOptions":
        """config의 mjcf 절(필드 이름과 같은 키, 일부만 있어도 됨) → MjcfOptions. YAML 목록은 tuple로 바꾼다."""
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def _v(a) -> str:
    return " ".join(f"{float(x):.10g}" for x in np.atleast_1d(a))


def _fullinertia(i: np.ndarray) -> str:
    return _v([i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]])


def tire_mesh_vertices(r: float, b: float, n_around: int, n_rings: int) -> np.ndarray:
    """반축 (r, b, r)인 얇은 타원체 표면의 점 (M, 3). 바퀴 축 = y. 볼록 껍질이 다각형 바퀴가 된다.

    폭 방향 위도 α ∈ [−π/2, π/2]에서 n_rings개 고리(양 끝은 극점 하나), 둘레 θ로 n_around개 점.
    """
    pts = []
    for alpha in np.linspace(-np.pi / 2, np.pi / 2, n_rings):
        if np.isclose(abs(alpha), np.pi / 2):
            pts.append([0.0, b * np.sign(alpha), 0.0])
            continue
        th = 2 * np.pi * np.arange(n_around) / n_around
        ring = np.stack([r * np.cos(alpha) * np.cos(th), np.full_like(th, b * np.sin(alpha)),
                         r * np.cos(alpha) * np.sin(th)], axis=1)
        pts.extend(ring.tolist())
    return np.array(pts)


def _robot_blocks(asset: BicycleAsset, opt: MjcfOptions) -> tuple[str, str, str, str]:
    """(asset 블록, 자전거 body 트리, actuator 블록, 접촉 속성 문자열). to_mjcf, robot_mjcf가 같은 부품을 쓴다."""
    p = asset.params
    o_rear = asset.rear_hub
    hw = opt.wheel_half_width
    vis = 'contype="0" conaffinity="0" group="1" rgba="{}"'
    contact = (f'friction="{opt.friction} 0 0" condim="3" solref="{_v(opt.solref)}" '
               f'solimp="{_v(opt.solimp)}"')

    meshes = []

    def tire(r: float, name: str) -> str:
        if opt.wheel_shape == "ellipsoid":
            return f'type="ellipsoid" size="{r:.10g} {hw:.10g} {r:.10g}"'
        if opt.wheel_shape == "cylinder":
            return f'type="cylinder" size="{r:.10g} {hw:.10g}" euler="90 0 0"'
        if opt.wheel_shape == "mesh":
            verts = tire_mesh_vertices(r, hw, opt.mesh_segments, opt.mesh_rings)
            meshes.append(f'<mesh name="{name}_mesh" vertex="{_v(verts.ravel())}"/>')
            return f'type="mesh" mesh="{name}_mesh"'
        raise ValueError(f"wheel_shape: {opt.wheel_shape}")

    def inertial(b: Body, origin: np.ndarray) -> str:
        return f'<inertial pos="{_v(b.com - origin)}" mass="{b.mass:.10g}" fullinertia="{_fullinertia(b.inertia)}"/>'

    rf, rw, ff, fw = asset.rear_frame, asset.rear_wheel, asset.front_frame, asset.front_wheel
    vis_rear = vis_front = vis_rw = vis_fw = ""
    vis_front_eq: list[str] = []
    tire_rgba = "0.1 0.1 0.1 1"
    if opt.visual_style:  # 데모용 겉모양 (충돌·질량 없음). 물리 바퀴는 투명하게 두고 충돌만 한다
        from bicycle_il.assets.visual import load_style, styled_visuals

        style = load_style(opt.visual_style)
        g = styled_visuals(asset, style, opt.visual_rgba or style["colors"]["frame_default"])
        vis_rear, vis_front = "\n      ".join(g["rear_frame"]), "\n        ".join(g["front_frame"])
        vis_rw = "".join("\n        " + x for x in g["rear_wheel"])
        vis_fw = "".join("\n          " + x for x in g["front_wheel"])
        tire_rgba = "0.1 0.1 0.1 0"
    elif opt.show_visual:
        com_r = 0.12 * (rf.mass / 85.0) ** (1.0 / 3.0)  # 뒷 차체 질량중심 표시. benchmark(탑승자 85 kg)에서 12 cm
        vis_rear = (f'<geom type="capsule" fromto="0 0 0 {_v(asset.steer_point - o_rear)}" size="0.02" '
                    f'{vis.format("0.3 0.3 0.35 1")}/>\n'
                    f'      <geom type="sphere" pos="{_v(rf.com - o_rear)}" size="{com_r:.4g}" {vis.format("0.2 0.45 0.8 0.6")}/>')
        for e in asset.equipment:  # 질량은 이미 inertial에 합쳐져 있다. 여기서는 위치만 보여 준다
            at = _pos(e.x, 0.0, -e.height) - (o_rear if e.body == "B" else asset.steer_point)
            box = (f'<geom name="{e.name}_marker" type="box" pos="{_v(at)}" size="0.08 0.05 0.05" '
                   f'{vis.format("0.93 0.63 0.0 0.9")}/>')
            if e.body == "B":
                vis_rear += "\n      " + box
            else:
                vis_front_eq.append(box)
        top = -asset.steer_axis * 0.45
        vis_front = (f'<geom type="capsule" fromto="{_v(top)} {_v(asset.front_hub - asset.steer_point)}" size="0.015" '
                     f'{vis.format("0.8 0.4 0.2 1")}/>')
        vis_front += "".join("\n        " + g for g in vis_front_eq)
    body = f"""<body name="rear_frame" pos="{_v(o_rear)}">
      <freejoint name="root"/>
      {inertial(rf, o_rear)}
      {vis_rear}
      <body name="rear_wheel" pos="0 0 0">
        <joint name="rear_hub" type="hinge" axis="0 1 0"/>
        {inertial(rw, o_rear)}
        <geom name="rear_tire" {tire(p.rR, "rear_tire")} rgba="{tire_rgba}" {contact}/>{vis_rw}
      </body>
      <body name="front_frame" pos="{_v(asset.steer_point - o_rear)}">
        <joint name="steer" type="hinge" axis="{_v(asset.steer_axis)}"/>
        {inertial(ff, asset.steer_point)}
        {vis_front}
        <body name="front_wheel" pos="{_v(asset.front_hub - asset.steer_point)}">
          <joint name="front_hub" type="hinge" axis="0 1 0"/>
          {inertial(fw, asset.front_hub)}
          <geom name="front_tire" {tire(p.rF, "front_tire")} rgba="{tire_rgba}" {contact}/>{vis_fw}
        </body>
      </body>
    </body>"""
    actuator = f"""<actuator>
    <velocity name="rear_drive" joint="rear_hub" kv="{opt.rear_drive_kv:.10g}"/>
  </actuator>"""
    assets = ("<asset>\n    " + "\n    ".join(meshes) + "\n  </asset>") if meshes else ""
    return assets, body, actuator, contact


def _header(asset: BicycleAsset, opt: MjcfOptions) -> str:
    return (f'<compiler angle="degree" inertiafromgeom="false" autolimits="true"/>\n'
            f'  <option timestep="{opt.timestep}" integrator="{opt.integrator}" gravity="0 0 {-asset.params.g}" '
            f'noslip_iterations="{opt.noslip_iterations}"/>')


def to_mjcf(asset: BicycleAsset, opt: MjcfOptions = MjcfOptions(), name: str = "bicycle") -> str:
    """바닥과 조명까지 포함한 MJCF 문자열 하나 (시뮬레이션용). 모든 body 프레임은 월드 축과 나란하고(기준 자세),
    관성은 <inertial fullinertia>로 직접 준다.

    제어 입력: ctrl[0] = 뒷바퀴 목표 각속도 [rad/s] (= v / rR).
    조향 관절에는 actuator가 없다 (T_δ = 0, 자기안정 검증용).
    """
    assets, body, actuator, contact = _robot_blocks(asset, opt)
    return f"""<mujoco model="{name}">
  {_header(asset, opt)}
  {assets}
  <visual><global offwidth="1280" offheight="720"/></visual>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 1" rgba="0.85 0.85 0.82 1" {contact}/>
    {body}
  </worldbody>
  {actuator}
</mujoco>
"""


def _comment(text: str) -> str:
    if "--" in text:
        raise ValueError("XML 주석에는 '--'를 쓸 수 없다")
    return "<!--\n" + "\n".join("  " + line for line in text.strip().splitlines()) + "\n-->"


def robot_mjcf(asset: BicycleAsset, opt: MjcfOptions = MjcfOptions(), name: str = "bicycle", comment: str = "") -> str:
    """자전거만 담은 MJCF (바닥·조명 없음). Isaac importer 등 다른 도구에 넘길 파일이다."""
    assets, body, actuator, _ = _robot_blocks(asset, opt)
    return f"""<mujoco model="{name}">
{_comment(comment) if comment else ""}
  {_header(asset, opt)}
  {assets}
  <worldbody>
    {body}
  </worldbody>
  {actuator}
</mujoco>
"""


def scene_mjcf(robot_file: str, opt: MjcfOptions = MjcfOptions(), name: str = "bicycle_scene", comment: str = "") -> str:
    """robot_file(같은 폴더의 상대 경로)을 include하고 바닥과 조명을 붙인 장면. MuJoCo 뷰어로 여는 파일이다."""
    contact = (f'friction="{opt.friction} 0 0" condim="3" solref="{_v(opt.solref)}" '
               f'solimp="{_v(opt.solimp)}"')
    return f"""<mujoco model="{name}">
{_comment(comment) if comment else ""}
  <include file="{robot_file}"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 1" rgba="0.85 0.85 0.82 1" {contact}/>
  </worldbody>
</mujoco>
"""
