"""MuJoCo로 3D 자전거를 굴리고 Meijaard 상태 [φ, δ, φ̇, δ̇]를 읽는다.

상태 읽기 (asset 좌표: x 전방, y 왼쪽, z 위)
    뒷 차체 자세 R = Rz(ψ) Rx(φ) Ry(θ)  (yaw → roll → pitch, Meijaard와 같은 순서)
        φ = asin(R[2, 1]),   ψ = atan2(−R[0, 1], R[1, 1])
    φ̇ = ω_world · e_heading,  e_heading = (cos ψ, sin ψ, 0)
        ZXY 분해에서 ω = ψ̇ e_z + φ̇ e_x' + θ̇ e_y''이고 e_x' ⟂ e_z, e_x' ⟂ e_y''라서 정확한 식이다.
    δ, δ̇ = steer 관절의 qpos, qvel (asset이 δ > 0 = 오른쪽 조향이 되도록 축을 잡음)
    v = 뒷바퀴 중심 속도의 진행 방향 성분

초기 조건
    기울기 φ0는 자전거 전체를 지면의 x축(두 바퀴 접지점을 잇는 선) 기준으로 돌려서 준다.
    roll 각속도 φ̇0도 같은 축 기준 회전으로 준다. 그래서 바퀴 접지점의 초기 속도가 접촉과 맞는다.
    바퀴 각속도는 미끄러짐 없는 구름 조건 v / r로 둔다.
    조향 초기값 δ0, δ̇0는 바퀴 구속 조건과 맞지 않는다. 조향만 돌려 놓으면 앞바퀴 접지점이 옆으로 미끄러지는 상태가
    되고, 시작하자마자 마찰 충격이 상태를 바꾼다(5 m/s에서 선형 예측과 δ0는 약 100%, δ̇0는 약 20% 어긋남, 2026-11-14 확인).
    조향 쪽을 흔들려면 steer_pulse()로 짧은 조향 토크를 주고 뗀다. 실제로 툭 치는 것과 같아 구속이 지켜진다.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from bicycle_il.assets.bicycle import BicycleAsset, MjcfOptions, to_mjcf
from bicycle_il.sim.state import heading_speed, meijaard_state
from bicycle_il.sim.trajectories import TrajectorySet, pad


@dataclass
class Trajectory:
    t: np.ndarray  # (T,) [s]
    x: np.ndarray  # (T, 4) [φ, δ, φ̇, δ̇] [rad, rad/s]
    v: np.ndarray  # (T,) 전진 속도 [m/s]
    fell: bool  # |φ|가 fall_angle을 넘었는지 (넘으면 기록을 멈춘다)
    diverged: bool = False  # 시뮬레이션이 발산했는지 (MuJoCo가 상태를 초기화함, 그 뒤 기록은 무의미해서 멈춘다)


def _with_imu(xml: str, site_pos_body: np.ndarray) -> str:
    """MJCF 문자열의 뒷 차체에 IMU site(body 좌표 site_pos_body)와 gyro·accelerometer 센서를 넣는다 (검증용)."""
    key = '<freejoint name="root"/>'
    if key not in xml or "</mujoco>" not in xml:
        raise ValueError("뒷 차체 freejoint 또는 </mujoco>를 찾지 못함")
    site = f'{key}\n      <site name="imu" pos="{" ".join(f"{float(a):.10g}" for a in site_pos_body)}" size="0.01"/>'
    sensors = '  <sensor>\n    <gyro name="imu_gyro" site="imu"/>\n    <accelerometer name="imu_acc" site="imu"/>\n  </sensor>\n</mujoco>'
    return xml.replace(key, site, 1).replace("</mujoco>", sensors, 1)


class MujocoBicycle:
    def __init__(self, asset: BicycleAsset, opt: MjcfOptions = MjcfOptions(), imu_mount: np.ndarray | None = None):
        """imu_mount: (3,) asset 좌표 [m]를 주면 뒷 차체 그 점에 MuJoCo 내장 gyro·accelerometer를 단다 (센서 모듈 검증용)."""
        self.asset, self.opt = asset, opt
        xml = to_mjcf(asset, opt)
        if imu_mount is not None:
            xml = _with_imu(xml, np.asarray(imu_mount, dtype=float) - asset.rear_hub)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._scratch = mujoco.MjData(self.model) if imu_mount is not None else None
        self.substep_hook = None  # step_steer_pd의 물리 step마다 부르는 함수 (검증용, 예: 센서값 평균)
        m = self.model
        self._q = {n: m.jnt_qposadr[m.joint(n).id] for n in ["root", "rear_hub", "steer", "front_hub"]}
        self._dq = {n: m.jnt_dofadr[m.joint(n).id] for n in ["root", "rear_hub", "steer", "front_hub"]}
        self._rear = m.body("rear_frame").id
        b = self._rear  # 실험 1(DR)에서 짐·마찰을 바꿨다가 되돌릴 기본값
        self._nominal = {"mass": float(m.body_mass[b]), "ipos": m.body_ipos[b].copy(), "inertia": m.body_inertia[b].copy(),
                         "iquat": m.body_iquat[b].copy(), "friction": m.geom_friction.copy()}
        self.payload_mass = 0.0  # [kg] 지금 실린 짐

    # ------------------------------------------------------------ 초기화
    def reset(self, v: float, phi0: float = 0.0, delta0: float = 0.0, phidot0: float = 0.0,
              deltadot0: float = 0.0) -> None:
        """직진 등속 v [m/s]에서 [φ0, δ0, φ̇0, δ̇0] [rad, rad/s]만큼 흔든 상태로 시작한다."""
        m, d, a = self.model, self.data, self.asset
        mujoco.mj_resetData(m, d)
        c, s = np.cos(phi0), np.sin(phi0)
        rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        q0, dq0 = self._q["root"], self._dq["root"]
        d.qpos[q0:q0 + 3] = rx @ a.rear_hub
        d.qpos[q0 + 3:q0 + 7] = [np.cos(phi0 / 2), np.sin(phi0 / 2), 0.0, 0.0]
        d.qpos[self._q["steer"]] = delta0
        omega = np.array([phidot0, 0.0, 0.0])  # 지면 x축 기준 회전
        d.qvel[dq0:dq0 + 3] = np.array([v, 0.0, 0.0]) + np.cross(omega, d.qpos[q0:q0 + 3])
        d.qvel[dq0 + 3:dq0 + 6] = rx.T @ omega  # freejoint 각속도는 body 좌표
        d.qvel[self._dq["steer"]] = deltadot0
        d.qvel[self._dq["rear_hub"]] = v / a.params.rR
        d.qvel[self._dq["front_hub"]] = v / a.params.rF
        d.ctrl[0] = v / a.params.rR
        mujoco.mj_forward(m, d)

    # ------------------------------------------------------------ 실험 1: 짐·마찰·옆 충격 (모델 값이라 reset 뒤에도 남는다)
    def set_payload(self, mass: float, pos: np.ndarray, size: tuple[float, float, float]) -> None:
        """짐 상자(질량 mass [kg], 질량중심 pos (3,) asset 좌표 [m], 크기 size [m])를 뒷 차체에 합친다. mass 0이면 짐을 내린다.

        합성은 Isaac 환경과 같은 함수(bicycle_il.rl.randomization.add_payload)로 한다. MuJoCo는 관성을 주축 값
        body_inertia와 주축 방향 body_iquat로 두므로, 합친 3×3 관성을 고유값 분해해 다시 넣고 mj_setConst로
        질량에 따라 정해지는 상수(subtree 질량, 구속 regularization의 invweight0 등)를 다시 계산한다.
        """
        import torch

        from bicycle_il.rl.randomization import add_payload

        m, b, nom = self.model, self._rear, self._nominal
        R0 = np.zeros(9)
        mujoco.mju_quat2Mat(R0, nom["iquat"])
        R0 = R0.reshape(3, 3)
        inertia0 = R0 @ np.diag(nom["inertia"]) @ R0.T  # body 축, 질량중심 기준
        f64 = lambda a: torch.as_tensor(np.asarray(a, dtype=float))[None]  # noqa: E731
        pos_body = np.asarray(pos, dtype=float) - self.asset.rear_hub
        mass_new, com_new, inertia_new = (a[0].numpy() for a in add_payload(
            f64(nom["mass"]), f64(nom["ipos"]), f64(inertia0), f64(mass), f64(pos_body), size))
        eigval, eigvec = np.linalg.eigh(inertia_new)
        if np.linalg.det(eigvec) < 0:  # 오른손 좌표계로
            eigvec[:, 2] *= -1
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, eigvec.reshape(-1))
        m.body_mass[b], m.body_ipos[b], m.body_inertia[b], m.body_iquat[b] = mass_new, com_new, eigval, quat
        mujoco.mj_setConst(m, self.data)
        self.payload_mass = float(mass)

    def set_friction(self, mu: float | None) -> None:
        """모든 충돌 형상(바퀴, 바닥)의 미끄럼 마찰을 mu로 둔다. None이면 기본값으로 되돌린다 (randomization 모듈 docstring)."""
        self.model.geom_friction[:] = self._nominal["friction"]
        if mu is not None:
            self.model.geom_friction[:, 0] = mu

    def add_roll_rate(self, dphidot: float, pivot_xy: np.ndarray) -> None:
        """옆 충격: 자전거 전체에 진행 방향 수평축 기준 roll 각속도 dphidot [rad/s]를 더한다 (> 0 = 오른쪽으로 넘어지는 쪽).

        회전축은 pivot_xy (2,)(뒷바퀴 접지점)를 지나는 진행 방향 수평선이다. reset의 φ̇0와 같은 방식이라 뒷바퀴
        접지점은 미끄러지지 않는다. 바퀴·조향은 관절이라 함께 돈다.
        """
        d, q0, dq0 = self.data, self._q["root"], self._dq["root"]
        _, psi = self.pose()
        domega = dphidot * np.array([np.cos(psi), np.sin(psi), 0.0])  # 월드 좌표
        lever = d.qpos[q0:q0 + 3] - np.array([pivot_xy[0], pivot_xy[1], 0.0])
        d.qvel[dq0:dq0 + 3] += np.cross(domega, lever)  # freejoint 선속도: 월드 좌표, body 원점
        R = d.xmat[self._rear].reshape(3, 3)
        d.qvel[dq0 + 3:dq0 + 6] += R.T @ domega  # freejoint 각속도: body 좌표
        mujoco.mj_forward(self.model, d)

    # ------------------------------------------------------------ 읽기
    def state(self) -> tuple[np.ndarray, float]:
        """([φ, δ, φ̇, δ̇], v). 계산은 엔진 공통 함수(bicycle_il.sim.state)로 한다."""
        d = self.data
        R = d.xmat[self._rear].reshape(3, 3)
        w, x, y, z = d.xquat[self._rear]
        quat_xyzw = np.array([x, y, z, w])
        dq0 = self._dq["root"]
        omega_world = R @ d.qvel[dq0 + 3:dq0 + 6]  # freejoint 각속도는 body 좌표
        st = meijaard_state(quat_xyzw[None], omega_world[None], np.array([d.qpos[self._q["steer"]]]),
                            np.array([d.qvel[self._dq["steer"]]]))[0]
        v = float(heading_speed(quat_xyzw[None], d.qvel[dq0:dq0 + 3][None])[0])
        return st, v

    def rigid_state(self) -> dict:
        """센서 모듈(bicycle_il.sensors) 입력: quat_xyzw (4,), lin_vel_origin_world (3,) (뒷바퀴 중심 = body 원점),
        omega_world (3,), steer, steer_rate, rear_hub_rate [rad, rad/s]. 월드 좌표."""
        d = self.data
        R = d.xmat[self._rear].reshape(3, 3)
        w, x, y, z = d.xquat[self._rear]
        dq0 = self._dq["root"]
        return {"quat_xyzw": np.array([x, y, z, w]), "lin_vel_origin_world": d.qvel[dq0:dq0 + 3].copy(),
                "omega_world": R @ d.qvel[dq0 + 3:dq0 + 6], "steer": float(d.qpos[self._q["steer"]]),
                "steer_rate": float(d.qvel[self._dq["steer"]]), "rear_hub_rate": float(d.qvel[self._dq["rear_hub"]])}

    def imu_sensors(self) -> tuple[np.ndarray, np.ndarray]:
        """MuJoCo 내장 IMU의 지금 상태 순간값 (gyro (3,) [rad/s], accelerometer (3,) [m/s²], site 좌표).

        mj_step 뒤의 sensordata는 step 전 상태의 값이라, 복사본에서 mj_forward를 다시 해 지금 상태 값을 읽는다(궤적에 영향 없음).
        """
        if self._scratch is None:
            raise RuntimeError("imu_mount 없이 만든 자전거")
        mujoco.mj_copyData(self._scratch, self.model, self.data)
        mujoco.mj_forward(self.model, self._scratch)
        return self._scratch.sensordata[0:3].copy(), self._scratch.sensordata[3:6].copy()

    def pose(self) -> tuple[np.ndarray, float]:
        """(뒷바퀴 중심 평면 위치 (2,) [m], 진행 방향 ψ [rad, 왼쪽 +]). ψ = atan2(−R[0,1], R[1,1]) (state 규약)."""
        R = self.data.xmat[self._rear].reshape(3, 3)
        return self.data.xpos[self._rear][:2].copy(), float(np.arctan2(-R[0, 1], R[1, 1]))

    def diverged(self) -> bool:
        """마지막 reset 이후 MuJoCo가 NaN·발산 경고를 냈는지. 이때 MuJoCo는 상태를 초기값으로 되돌려 계속 진행한다."""
        w = self.data.warning
        return any(w[k].number > 0 for k in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                                             mujoco.mjtWarning.mjWARN_BADQACC))

    def steer_pulse(self, torque: float, duration: float) -> None:
        """조향 관절에 torque [N·m]를 duration [s] 동안 준 뒤 뗀다 (T_δ > 0 = 오른쪽으로 꺾는 토크)."""
        self.set_steer_torque(torque)
        self.step(duration)
        self.set_steer_torque(0.0)

    # ------------------------------------------------------------ 조향 입력
    def set_steer_torque(self, torque: float) -> None:
        """조향 관절 토크 T_δ [N·m]를 건다 (T_δ > 0 = 오른쪽으로 꺾는 토크). 다시 바꿀 때까지 유지된다. reset이 0으로 되돌린다."""
        self.data.qfrc_applied[self._dq["steer"]] = torque

    def set_steer_pd(self, kp: float, kd: float, target: float = 0.0) -> None:
        """조향 관절에 PD를 건다: T_δ = −kp·(δ − target) − kd·δ̇  [N·m/rad, N·m·s/rad, rad].

        MuJoCo 관절 스프링·감쇠(passive force)로 넣어서 RK4의 각 단계마다 계산된다. 모델 값이라 reset 뒤에도 남는다.
        kp = kd = 0이면 자유 조향(자기안정 검증 조건)으로 돌아간다.
        """
        m = self.model
        m.jnt_stiffness[m.joint("steer").id] = kp
        m.dof_damping[self._dq["steer"]] = kd
        m.qpos_spring[self._q["steer"]] = target

    def step(self, duration: float) -> None:
        """duration [s] 동안 진행한다 (timestep의 정수배로 반올림, 최소 1 step)."""
        mujoco.mj_step(self.model, self.data, nstep=max(1, int(round(duration / self.model.opt.timestep))))

    def step_steer_pd(self, target: float, kp: float, kd: float, torque_limit: float, duration: float) -> None:
        """조향각 목표 target [rad]를 토크 한계가 있는 PD로 따라가며 duration [s] 진행한다.

        물리 step마다 T_δ = clip(kp·(target − δ) − kd·δ̇, ±torque_limit)을 계산해 그 step 동안 유지한다.
        set_steer_pd(관절 스프링)와 달리 토크 한계가 있다. Isaac 환경의 조향 actuator(effort limit)에 해당한다.
        """
        d = self.data
        q, dq = self._q["steer"], self._dq["steer"]
        for _ in range(max(1, int(round(duration / self.model.opt.timestep)))):
            u = kp * (target - d.qpos[q]) - kd * d.qvel[dq]
            d.qfrc_applied[dq] = min(max(u, -torque_limit), torque_limit)
            mujoco.mj_step(self.model, d)
            if self.substep_hook is not None:
                self.substep_hook()

    def set_rear_speed(self, v: float) -> None:
        """뒷바퀴 속도 actuator 목표를 진행 속도 v [m/s]로 둔다 (각속도 = v / 뒷바퀴 반지름)."""
        self.data.ctrl[0] = v / self.asset.params.rR

    def run(self, duration: float, record_dt: float, fall_angle: float = np.deg2rad(45.0)) -> Trajectory:
        """reset 이후 duration [s] 동안 진행하며 record_dt 간격으로 상태를 기록한다."""
        m, d = self.model, self.data
        every = max(1, int(round(record_dt / m.opt.timestep)))
        n_rec = int(round(duration / (every * m.opt.timestep))) + 1
        ts, xs, vs, fell, div = [], [], [], False, False
        for k in range(n_rec):
            x, v = self.state()
            ts.append(d.time), xs.append(x), vs.append(v)
            if abs(x[0]) > fall_angle:
                fell = True
                break
            if k < n_rec - 1:
                mujoco.mj_step(m, d, nstep=every)
                if self.diverged():
                    div = True
                    break
        return Trajectory(np.array(ts), np.array(xs), np.array(vs), fell, div)


def simulate_set(sim: MujocoBicycle, speeds, perts: list[dict], duration: float, record_dt: float) -> TrajectorySet:
    """속도 × 섭동마다 reset → (조향 펄스) → 현재 조향 설정으로 굴려 TrajectorySet (엔진 공통 형식)으로 모은다.

    섭동 p의 키 [deg, deg/s, N·m, s]: phi_deg, delta_deg, phidot_deg_s, deltadot_deg_s, steer_pulse_nm + steer_pulse_s.
    조향 펄스는 기록 전에 끝나므로 t = 0이 펄스가 끝난 순간이다.
    """
    T = int(round(duration / record_dt)) + 1
    vs, ids, xs = [], [], []
    for v in speeds:
        for k, p in enumerate(perts):
            sim.reset(float(v), phi0=np.deg2rad(p.get("phi_deg", 0.0)), delta0=np.deg2rad(p.get("delta_deg", 0.0)),
                      phidot0=np.deg2rad(p.get("phidot_deg_s", 0.0)),
                      deltadot0=np.deg2rad(p.get("deltadot_deg_s", 0.0)))
            if p.get("steer_pulse_nm"):
                sim.steer_pulse(p["steer_pulse_nm"], p["steer_pulse_s"])
            tr = sim.run(duration, record_dt)
            vs.append(float(v)), ids.append(k), xs.append(tr.x)
    return TrajectorySet(np.array(vs), np.array(ids), np.arange(T) * record_dt, pad(xs, T))
