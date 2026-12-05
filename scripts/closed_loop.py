"""CPU MuJoCo rollout shared by the public evaluation entry points."""
import zlib
from pathlib import Path

import numpy as np
import torch
import yaml

_W = {}


def load_cfg(path="configs/mujoco.yaml"):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open("configs/controller.yaml") as f:
        cfg["controller_cfg"] = yaml.safe_load(f)
    with open("configs/sdd.yaml") as f:
        cfg["sdd_cfg"] = yaml.safe_load(f)
    cfg["student_checkpoint"] = cfg["controller_cfg"]["student"]["checkpoint"]
    cfg["loop"]["v_cap"] = cfg["controller_cfg"]["v_max_cap_m_s"]
    return cfg


def window_spec(cfg: dict):
    from bicycle_il.data.windows import WindowSpec

    return WindowSpec.from_config(cfg["sdd_cfg"]["windows"], cfg["sdd_cfg"]["feasibility"])


def load_scene(cfg: dict, video: str):
    from bicycle_il.hier.scene import load_video

    cache = _W.setdefault("scenes", {})
    if video not in cache:
        s = cfg["sdd_cfg"]
        d, sm = s["data"], s["smoothing"]
        with open(d["scales"]) as f:
            scale = float(yaml.safe_load(f)[cfg["scene"]][video]["scale"])
        cache.clear()  # 영상 하나만 들고 있는다 (메모리)
        cache[video] = load_video(d["root"], cfg["scene"], video, scale, float(d["fps"]), float(s["windows"]["hz"]),
                                  int(d["max_gap_frames"]), sm["window_s"], sm["order"], sm["min_speed_m_s"], s["map"]["res_m"])
    return cache[video]


def episodes(cfg: dict, vs) -> list:
    from bicycle_il.hier.scene import episodes_for_video

    e = cfg["episodes"]
    return episodes_for_video(vs, window_spec(cfg), e["v_start_m_s"], e["kappa_start_per_m"], e["min_length_m"], e["min_duration_s"])


def ep_seed(key: str) -> int:
    return zlib.crc32(key.encode()) % 100_000


def _init(cfg: dict, ckpt: str) -> None:
    if "sim" in _W:
        return
    torch.set_num_threads(1)
    from bicycle_il.data.maps import ego_points
    from bicycle_il.planner.load import load_planner
    from bicycle_il.rl.eval_conditions import make_sim, setup
    from bicycle_il.rl.policy import StudentPolicy
    from bicycle_il.rl.student import StudentSpec
    from bicycle_il.rl.student_rollout import StudentController
    from bicycle_il.sensors import SensorSpec

    s = setup(cfg, cfg.get("bicycle"))
    sim, task = make_sim(s, {}, "rl")
    dt = cfg["baseline_cfg"]["control_dt"]
    spec = StudentSpec.from_config(cfg["student"], cfg["distill_cfg"]["variants"][cfg["student"]])
    sensor_spec = SensorSpec.from_config(cfg["sensors_cfg"], dt, tuple(s["asset"].rear_hub))
    ckpts = {ckpt} | {mc["student_checkpoint"] for mc in cfg["modes"].values() if mc.get("student_checkpoint")}
    students = {c: StudentController(sim, task, spec, StudentPolicy.from_checkpoint(c), sensor_spec, s["params"].rR) for c in ckpts}
    dev = cfg.get("planner_device", "auto")
    dev = ("mps" if torch.backends.mps.is_available() else "cpu") if dev == "auto" else dev
    planners = {m: load_planner(mc["planner"], device=dev) for m, mc in cfg["modes"].items() if "planner" in mc}
    cr = cfg["sdd_cfg"]["map"]["crop"]
    _W.update(sim=sim, task=task, pd=s["pd"], students=students, student_default=ckpt, params=s["params"], planners=planners, dt=dt,
              crop_pts=ego_points(cr["front_m"], cr["back_m"], cr["side_m"], tuple(cr["hw"])))


def run_chunk(job: tuple) -> list[dict]:
    cfg, ckpt, video, keys, record_keys = job
    _init(cfg, ckpt)
    from bicycle_il.hier.loop import LoopConfig, human_reference, run_episode
    from bicycle_il.hier.route import plan_route
    from bicycle_il.hier.scene import map_without

    vs = load_scene(cfg, video)
    eps = {e.key: e for e in episodes(cfg, vs)}
    spec, lc, mc = window_spec(cfg), LoopConfig.from_config(cfg["loop"]), cfg["sdd_cfg"]["map"]
    W = _W
    rows = []
    for key in keys:
        ep = eps[key]
        gm = map_without(vs, ep.k_ego, mc["res_m"], mc["dilate_m"])
        route = plan_route(gm, ep.start_xy, ep.owner_xy, cfg["route"]["edge_weight"], cfg["route"]["edge_d0_m"])
        if route is None:
            rows.append({"key": key, "video": video, "mode": "no_route"})
            continue
        rows.append(human_reference(ep, vs, gm, spec, lc) | {"video": video, "route_length_m": route.length})
        for mode, mcfg in cfg["modes"].items():
            lcm = LoopConfig.from_config(cfg["loop"] | mcfg.get("loop", {}))
            student = W["students"][mcfg.get("student_checkpoint") or W["student_default"]]
            student.start(cfg["noise_seed"] + ep_seed(key))
            motor = None
            if cfg.get("steer_motor") == "dr":  # 에피소드마다 같은 모터 값 (방식 사이 짝)
                from bicycle_il.rl.steer_motor import SteerMotor, SteerMotorSpec

                motor = SteerMotor(SteerMotorSpec.from_config(cfg["task_cfg"]["steer_motor"]), 1, W["dt"], dtype=torch.float64,
                                   generator=torch.Generator().manual_seed(ep_seed(key)))
            out = run_episode(W["sim"], W["task"], W["pd"], student, W["params"].w, W["params"].rR, ep, vs, gm, route, spec,
                              lcm, "flow" if "planner" in mcfg else "astar", W["planners"].get(mode), W["crop_pts"],
                              astar_speed=float(np.clip(ep.human_length_m / ep.human_duration_s, lc.v_min, lc.v_cap)),
                              seed=ep_seed(key), record=key in record_keys, crop_cfg=mc["crop"], steer_motor=motor)
            out |= {"video": video, "mode": mode}
            if key in record_keys:
                out["route"] = route.xy
                out["human_future"] = ep.human_future
                out["owner"] = ep.owner_xy
                out["m0"] = ep.m0
                out["k_ego"] = ep.k_ego
            rows.append(out)
    return rows
