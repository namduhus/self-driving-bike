"""과제 함수(BalanceTask)로 MuJoCo 자전거를 한 에피소드 굴린다 (Mac에서 정책 평가·기준선용).

Isaac 환경(isaac/의 BalanceEnv)과 같은 순서로 진행한다.
    관측(직전 행동 포함) → 정책 → 행동 변환 → 물리 진행 → 종료·보상(물리 뒤 상태로)
    조향각 모드: 물리 step마다 토크 한계가 있는 PD (MujocoBicycle.step_steer_pd, Isaac의 implicit PD + effort limit)
    토크 모드: 조향 토크를 제어 주기 동안 유지

policy(obs, x, v, v_target) → action
    obs (1, OBS_DIM) float64 텐서, x (4,) [φ, δ, φ̇, δ̇], v 진행 속도 [m/s], v_target [m/s] → action (2,) numpy
보상은 정책 step마다의 값을 그대로 더한다(× step_dt 없음). Isaac TensorBoard 값과 비교하려면 × control_dt.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from bicycle_il.rl.balance_task import BalanceTask
from bicycle_il.sim.mujoco_bicycle import MujocoBicycle

Policy = Callable[[torch.Tensor, np.ndarray, float, float], np.ndarray]


@dataclass(frozen=True)
class SteerPD:
    kp: float  # [N·m/rad]
    kd: float  # [N·m·s/rad]


def rollout(sim: MujocoBicycle, task: BalanceTask, policy: Policy, reset: dict, control_dt: float,
            pd: SteerPD | None = None, duration: float | None = None, record: bool = False) -> dict:
    """reset: {v_target, phi0, phidot0} [m/s, rad, rad/s]. 직진 v_target에서 출발한다.

    Returns: length_s, return, terms(항별 합), fell(넘어짐·핸들 돌아감·발산), diverged
        record=True면 t (n+1,), x (n+1, 4), v (n+1,), action (n, 2), steer_cmd (n,) [rad 또는 N·m]도 담는다
    """
    if task.mode == "steer_angle" and pd is None:
        raise ValueError("조향각 모드에는 PD 이득이 필요하다")
    f64 = dict(dtype=torch.float64)
    v_t = torch.tensor([reset["v_target"]], **f64)
    sim.reset(reset["v_target"], phi0=reset["phi0"], phidot0=reset["phidot0"])
    prev_a = torch.zeros(1, 2, **f64)
    n_steps = int(round((duration if duration is not None else task.episode_length_s) / control_dt))
    ret, terms_sum, fell, div, k = 0.0, {}, False, False, -1
    x, v = sim.state()
    xs, vs, acts, cmds = [x], [v], [], []
    for k in range(n_steps):
        obs = task.observe(torch.tensor(x[None], **f64), torch.tensor([v], **f64), v_t, prev_a)
        a = torch.tensor(np.asarray(policy(obs, x, v, reset["v_target"]), dtype=float)[None], **f64)
        steer, speed = task.command(a, v_t)
        sim.set_rear_speed(float(speed[0]))
        if task.mode == "steer_angle":
            sim.step_steer_pd(float(steer[0]), pd.kp, pd.kd, task.steer_torque_max, control_dt)
        else:
            sim.set_steer_torque(float(steer[0]))
            sim.step(control_dt)
        div = sim.diverged()
        x, v = sim.state()
        x2t, v2t = torch.tensor(x[None], **f64), torch.tensor([v], **f64)
        term = task.terminated(x2t) | div
        r, terms = task.reward(x2t, v2t, v_t, a, prev_a, term)
        ret += float(r[0])
        for name, val in terms.items():
            terms_sum[name] = terms_sum.get(name, 0.0) + float(val[0])
        prev_a = a
        if record:
            xs.append(x), vs.append(v), acts.append(a[0].numpy()), cmds.append(float(steer[0]))
        if bool(term[0]):
            fell = True
            break
    out = {"length_s": (k + 1) * control_dt, "return": ret, "terms": terms_sum, "fell": fell, "diverged": div}
    if record:
        out |= {"t": np.arange(len(xs)) * control_dt, "x": np.array(xs), "v": np.array(vs),
                "action": np.array(acts).reshape(-1, 2), "steer_cmd": np.array(cmds)}
    return out


# ---------------------------------------------------------------- 2-2 경로 추종
PathController = Callable[[torch.Tensor, dict], np.ndarray]


def path_rollout(sim: MujocoBicycle, task, paths, controller: PathController, reset: dict, control_dt: float,
                 pd: SteerPD | None = None, duration: float | None = None, record: bool = False,
                 kick: dict | None = None, v_max_fn: Callable[[float], float] | None = None, steer_motor=None,
                 finish_s: float | None = None) -> dict:
    """PathTask로 MuJoCo 자전거를 경로 하나 위에서 굴린다 (Isaac 2-2 환경과 같은 순서).

        관측(직전 행동 포함) → controller → 행동 변환 → 구동 한계(v_ref) → 물리 → 투영 → 종료·보상
    paths: bicycle_il.rl.path.Paths, env 1개(float64). 경로 시작점·방향과 자전거 출발 자세가 같다(원점, +x).
    reset: {v_max, v0, phi0, phidot0}. 위치는 뒷바퀴 접지점(state.rear_contact_xy)으로 잰다.
    controller(obs (1, obs_dim), info) → action (2,). info: x, v, v_max, v_ref, s, e_y, e_psi, psi, contact, wp (K, 2) ego [m]
    끝: 넘어짐·이탈·발산(fell), 시간 제한, 또는 경로 끝(waypoint를 다 볼 수 없는 지점, path_end).
    kick: {t [s], roll_rate [rad/s]} 옆 충격 (실험 1). t가 지난 첫 정책 step의 관측 전에 MujocoBicycle.add_roll_rate로
        roll 각속도를 한 번 더한다. 짐·마찰은 sim(set_payload, set_friction)에, 짐 실은 질량은 task.mass에 미리 둔다.
    v_max_fn: 시각 t [s] → 상한 속도 v_max [m/s] (5단계 연결 점검: 위 층이 재계획마다 v_max를 바꿈). 정책 step마다 관측 전에
        v_max_fn(k·control_dt)로 바꾸고 같은 값을 그 step의 보상에 쓴다. None이면 reset["v_max"]로 일정(학습과 같음).
    steer_motor: bicycle_il.rl.steer_motor.SteerMotor (env 1개, 5단계). 조향각 목표를 모터 모델에 거친 뒤 PD에 넣는다.
        여기서 reset하지 않는다 (부르는 쪽이 에피소드마다 reset해서 값을 뽑는다). None이면 바로 PD (2–3단계와 같음)

    finish_s: 기준 경로를 따라 완주할 거리 [m]. 이후에도 관측용 waypoint를 제공할 수 있어야 한다.
    Returns: length_s, distance(진행한 호 길이), return, terms, fell, path_end
        record=True면 t, x (n+1, 4), v, v_ref, v_cmd, v_max, s, e_y, e_psi, xy(접지점), action (n, 2), kappa(s)
        (v_max[j]는 기록 j 직전 정책 step에 쓴 값, 첫 기록은 reset 값)
    """
    from bicycle_il.rl import path as P
    from bicycle_il.sim.state import rear_contact_xy

    f64 = dict(dtype=torch.float64)
    t = lambda a: torch.as_tensor(np.atleast_1d(a), **f64)  # noqa: E731
    if task.mode == "steer_angle" and pd is None:
        raise ValueError("조향각 모드에는 PD 이득이 필요하다")
    r_rear = sim.asset.params.rR
    v_max = float(reset["v_max"])
    sim.reset(float(reset["v0"]), phi0=float(reset["phi0"]), phidot0=float(reset["phidot0"]))
    v_ref = t(float(reset["v0"]))
    idx = torch.zeros(1, dtype=torch.long)
    prev_a = torch.zeros(1, 2, **f64)
    end_s = (paths.num_points - 1) * paths.ds - task.waypoint_count * task.waypoint_spacing
    if finish_s is not None:
        if not 0 < finish_s <= end_s:
            raise ValueError("Finish must lie on the path with enough remaining preview")
        end_s = finish_s

    def measure(idx_prev):
        x, v = sim.state()
        hub, psi = sim.pose()
        c = rear_contact_xy(hub[None], np.array([psi]), np.array([x[0]]), r_rear)[0]
        pr = P.project(paths, t(c)[None], t(psi), idx_prev)
        return x, v, psi, c, pr

    x, v, psi, c, pr = measure(idx)
    n_steps = int(round((duration if duration is not None else task.episode_length_s) / control_dt))
    ret, terms_sum, fell, path_end, k = 0.0, {}, False, False, -1
    rec = {key: [] for key in ("x", "v", "v_ref", "v_cmd", "v_max", "s", "e_y", "e_psi", "xy", "action", "kappa")}

    def push(v_cmd=np.nan, a=None):
        rec["x"].append(x), rec["v"].append(v), rec["v_ref"].append(float(v_ref[0])), rec["v_cmd"].append(v_cmd)
        rec["v_max"].append(v_max)
        rec["s"].append(float(pr["s"][0])), rec["e_y"].append(float(pr["e_y"][0]))
        rec["e_psi"].append(float(pr["e_psi"][0])), rec["xy"].append(c)
        rec["kappa"].append(float(P.kappa_at(paths, pr["s"][:, None])[0, 0]))
        if a is not None:
            rec["action"].append(a)

    if record:
        push()
    kicked = kick is None
    for k in range(n_steps):
        if not kicked and k * control_dt >= kick["t"]:
            sim.add_roll_rate(float(kick["roll_rate"]), c)
            x, v, psi, c, pr = measure(pr["idx"])
            kicked = True
        if v_max_fn is not None:
            v_max = float(v_max_fn(k * control_dt))
        wp = P.waypoints_ego(paths, pr["s"], t(c)[None], t(psi), task.waypoint_spacing, task.waypoint_count)
        obs = task.observe(t(x)[None], t(v), t(v_max), v_ref, pr["e_y"], pr["e_psi"], wp, prev_a)
        info = {"x": x, "v": v, "v_max": v_max, "v_ref": float(v_ref[0]), "s": float(pr["s"][0]),
                "e_y": float(pr["e_y"][0]), "e_psi": float(pr["e_psi"][0]), "psi": psi, "contact": c, "wp": wp[0].numpy()}
        a = torch.as_tensor(np.asarray(controller(obs, info), dtype=float)[None], **f64)
        steer, v_cmd = task.command(a)
        if steer_motor is not None and task.mode == "steer_angle":
            steer = steer_motor.step(steer.to(steer_motor.y.dtype)).to(steer.dtype)
        v_ref = task.drive_step(v_ref, v_cmd, t(v), control_dt)
        sim.set_rear_speed(float(v_ref[0]))
        if task.mode == "steer_angle":
            sim.step_steer_pd(float(steer[0]), pd.kp, pd.kd, task.steer_torque_max, control_dt)
        else:
            sim.set_steer_torque(float(steer[0]))
            sim.step(control_dt)
        s_prev = pr["s"]
        x, v, psi, c, pr = measure(pr["idx"])
        progress = (pr["s"] - s_prev) / control_dt
        term = task.terminated(t(x)[None], pr["e_y"]) | sim.diverged()
        rew, terms = task.reward(t(x)[None], t(v), t(v_max), progress, pr["e_y"], pr["e_psi"], a, prev_a, term)
        ret += float(rew[0])
        for name, val in terms.items():
            terms_sum[name] = terms_sum.get(name, 0.0) + float(val[0])
        prev_a = a
        if record:
            push(float(v_cmd[0]), a[0].numpy())
        if bool(term[0]):
            fell = True
            break
        if float(pr["s"][0]) >= end_s:
            path_end = True
            break
    out = {"length_s": (k + 1) * control_dt, "distance": float(pr["s"][0]), "return": ret, "terms": terms_sum,
           "fell": fell, "path_end": path_end}
    if record:
        n = len(rec["x"])
        out |= {"t": np.arange(n) * control_dt, **{key: np.array(val) for key, val in rec.items()}}
    return out
