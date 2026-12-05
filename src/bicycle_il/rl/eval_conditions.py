"""MuJoCo 경로 주행 평가의 시험 조건 (2-2 실험 1 강건성 평가, 3단계 student 평가 공통). Mac, GPU 없음.

설정 (scripts/stage2/eval_robust_mujoco.py, scripts/stage3/eval_students_mujoco.py의 cfg)
    baseline_cfg  configs/stage2/path_baseline_mujoco.yaml 내용 (자전거·MJCF·제어 주기·LQR·속도 규칙)
    task_cfg      경로 과제 설정 내용, steer_pd {kp, damping_ratio}, episodes {n, seed}
조건 (cfg["conditions"]의 항목, 모두 선택)
    bicycle               시뮬레이션 몸체만 바꾼다 (장비 추가 등). 제어기(LQR gain, 조향 PD)는 기본 몸체로 만든 그대로
    payload               짐 {mass_kg, x_frac_wheelbase, height_m, size_m}. 뒷 차체에 합치고 구동 한계에 짐 실은 질량을 쓴다
    friction              바퀴·바닥 마찰
    kappa_range_per_m     곡선 구간 |κ| 범위,  speed_max_range_m_s  상한 속도 v_max 분포
    path                  경로 분포 설정 덮어쓰기 (path_task.yaml path 절의 키, 예: {straight_prob: 1.0} = 직선만)
    kick                  옆 충격 {roll_rate_deg_s, t_range_s}: 에피소드마다 시각 U[t_range]과 방향 ±
경로·초기 상태·충격은 (seed, 조건)으로 정해져 제어기마다 같다.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

LQR = "lqr"


def setup(cfg: dict, sim_bicycle: str | None = None) -> dict:
    """sim_bicycle: 조건이 시뮬레이션 자전거만 바꿀 때(장비 추가 등)의 자전거 정의. LQR gain·조향 PD는 기본 자전거로 만든다
    (제어기는 바뀐 몸체를 모른다). 구동 한계에는 시뮬레이션 자전거의 질량을 쓴다.

    → {params (시뮬레이션 몸체), asset, tasks {"rl": 조향각 모드, LQR: 토크 모드}, pd, ctrl (경로 LQR), mjcf}
    """
    from bicycle_il.assets import MjcfOptions, benchmark_bicycle, load_bicycle
    from bicycle_il.dynamics import whipple_matrices
    from bicycle_il.experts.path_lqr import PathLqrController, PathLqrWeights, build_path_gain_schedule
    from bicycle_il.rl.mujoco_rollout import SteerPD
    from bicycle_il.rl.path_task import PathTask

    base, task_cfg = cfg["baseline_cfg"], cfg["task_cfg"]
    params, equipment = load_bicycle(base["bicycle"])
    mats = whipple_matrices(params)
    if sim_bicycle is not None:
        params_sim, equipment_sim = load_bicycle(sim_bicycle)
        asset = benchmark_bicycle(params_sim, equipment_sim)
    else:
        params_sim, asset = params, benchmark_bicycle(params, equipment)
    mk = lambda mode: PathTask.from_config({**task_cfg, "action": {**task_cfg["action"], "mode": mode}},  # noqa: E731
                                           mass=asset.total_mass, wheel_radius=params.rR)
    tasks = {"rl": mk("steer_angle"), LQR: mk("steer_torque")}
    kp = cfg["steer_pd"]["kp"]
    pd = SteerPD(kp, 2 * cfg["steer_pd"]["damping_ratio"] * math.sqrt(kp * mats.M[1, 1]))
    lq, vg = base["lqr"], base["lqr"]["v_grid"]
    sched = build_path_gain_schedule(mats, params, np.arange(vg["min"], vg["max"] + 1e-9, vg["step"]), base["control_dt"],
                                     PathLqrWeights.from_config(lq["weights"]), torque_limit=tasks[LQR].steer_torque_max)
    ctrl = PathLqrController(mats, params, sched, tasks[LQR].steer_torque_max,
                             math.radians(base["speed_rule"]["phi_limit_deg"]), base["speed_rule"]["window_s"],
                             lq["kappa_preview_s"])
    return {"params": params_sim, "asset": asset, "tasks": tasks, "pd": pd, "ctrl": ctrl,
            "mjcf": MjcfOptions.from_config(base["mjcf"])}


def make_sim(s: dict, cond: dict, kind: str):
    """조건의 MuJoCo 자전거 (짐·마찰 적용)와 과제 (짐 실은 질량). s = setup(...), kind "rl" | LQR. → (sim, task)"""
    from bicycle_il.sim.mujoco_bicycle import MujocoBicycle

    task = s["tasks"][kind]
    sim = MujocoBicycle(s["asset"], s["mjcf"])
    if "payload" in cond:  # 짐 질량중심: asset 좌표 (x = 휠베이스 비율 × w, 0, 높이)
        p = cond["payload"]
        sim.set_payload(p["mass_kg"], np.array([p["x_frac_wheelbase"] * s["params"].w, 0.0, p["height_m"]]), tuple(p["size_m"]))
        task = dataclasses.replace(task, mass=task.mass + p["mass_kg"])
    sim.set_friction(cond.get("friction"))
    return sim, task


def episodes_for(cfg: dict, cond: dict, task) -> tuple:
    """조건의 경로 n개, 초기 상태, 옆 충격 목록. 같은 seed라 제어기마다 같다."""
    from bicycle_il.rl import path as PT

    path_cfg = dict(cfg["task_cfg"]["path"]) | cond.get("path", {})
    if "kappa_range_per_m" in cond:
        path_cfg["kappa_range_per_m"] = cond["kappa_range_per_m"]
    if "speed_max_range_m_s" in cond:  # 상한 속도 v_max 분포를 바꾼 조건
        task = dataclasses.replace(task, speed_max_range=tuple(cond["speed_max_range_m_s"]))
    n, seed = cfg["episodes"]["n"], cfg["episodes"]["seed"]
    g = torch.Generator().manual_seed(seed)
    paths = PT.generate(PT.PathSpec.from_config(path_cfg), n, g, dtype=torch.float64)
    resets = task.sample_reset(n, g)
    kicks = [None] * n
    if "kick" in cond:
        k = cond["kick"]
        gk = torch.Generator().manual_seed(seed + 1)
        lo, hi = k["t_range_s"]
        t = lo + (hi - lo) * torch.rand(n, generator=gk, dtype=torch.float64)
        sign = torch.where(torch.rand(n, generator=gk, dtype=torch.float64) < 0.5, -1.0, 1.0)
        kicks = [{"t": float(t[i]), "roll_rate": float(sign[i]) * math.radians(k["roll_rate_deg_s"])} for i in range(n)]
    return paths, resets, kicks


def episode_record(out: dict, task, reset: dict, kick: dict | None, dt: float) -> dict:
    """path_rollout(record=True) 결과 → 에피소드 요약. 실패 이유는 마지막 상태로: 넘어짐 |φ|, 핸들 |δ|, 경로 이탈 |e_y|, 발산 순."""
    reason = None
    if out["fell"]:
        x_end, ey_end = out["x"][-1], abs(out["e_y"][-1])
        reason = ("넘어짐" if abs(x_end[0]) > task.fail_phi else "핸들" if abs(x_end[1]) > task.fail_delta
                  else "이탈" if ey_end > task.fail_e_y else "발산")
    return {"fell": out["fell"], "length_s": out["length_s"], "distance": out["distance"],
            "return_x_dt": out["return"] * dt, "v_max": reset["v_max"],
            "mean_abs_e_y": float(np.mean(np.abs(out["e_y"]))),
            "speed_ratio": float(np.mean(out["v"]) / reset["v_max"]),
            "max_abs_phi_deg": float(np.degrees(np.abs(out["x"][:, 0]).max())),
            "fail_reason": reason, "kick": kick}


def summarize(eps: list[dict]) -> dict:
    reasons = [e["fail_reason"] for e in eps if e["fail_reason"]]
    return {"fall_fraction": float(np.mean([e["fell"] for e in eps])),
            "fail_reasons": {r: reasons.count(r) for r in sorted(set(reasons))},
            "mean_abs_e_y_m": float(np.mean([e["mean_abs_e_y"] for e in eps])),
            "mean_speed_ratio": float(np.mean([e["speed_ratio"] for e in eps])),
            "mean_return_x_dt": float(np.mean([e["return_x_dt"] for e in eps])),
            "mean_distance_m": float(np.mean([e["distance"] for e in eps]))}
