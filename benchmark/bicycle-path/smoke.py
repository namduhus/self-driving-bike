"""Run a straight or composite course with the stage-5 student or its teacher."""
import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import mujoco
import numpy as np
import torch
import yaml

from bicycle_il.rl.eval_conditions import episode_record, make_sim, setup
from bicycle_il.rl.mujoco_rollout import path_rollout
from bicycle_il.rl.path import integrate
from bicycle_il.rl.policy import ActorMLP, StudentPolicy, verify_checkpoint
from bicycle_il.rl.student import StudentSpec
from bicycle_il.rl.student_rollout import StudentController
from bicycle_il.sensors import SensorSpec
from scripts.closed_loop import load_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controller", choices=("student", "teacher"), default="student")
    parser.add_argument("--course", choices=("straight", "figure5"), default="straight")
    parser.add_argument("--speed", type=float, choices=(2.0, 3.0, 4.0, 4.5), default=3.0,
                        help="Initial speed and speed cap in m/s.")
    args = parser.parse_args()
    outdir = args.out
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg = load_cfg("configs/mujoco.yaml")
    role = args.controller
    controller = yaml.safe_load(Path("configs/controller.yaml").read_text())[role]
    ckpt = controller["checkpoint"]
    info = verify_checkpoint(ckpt, **controller["expect"])
    setup_data = setup(cfg, cfg["bicycle"])
    sim, task = make_sim(setup_data, {}, "rl")
    dt = cfg["baseline_cfg"]["control_dt"]
    if role == "student":
        name = controller["variant"]
        spec = StudentSpec.from_config(name, cfg["distill_cfg"]["variants"][name])
        sensor = SensorSpec.from_config(cfg["sensors_cfg"], dt, tuple(setup_data["asset"].rear_hub))
        policy = StudentController(sim, task, spec, StudentPolicy.from_checkpoint(ckpt), sensor, setup_data["params"].rR)
        policy.start(1000)
        timing_scope = "sensor read, student observation and action; excludes physics and actuator conversion"
    else:
        actor = ActorMLP.from_checkpoint(ckpt)

        def policy(obs, state):
            return actor(obs).numpy()[0]

        timing_scope = "teacher action from prepared true-state observation; excludes physics and actuator conversion"
    # path_rollout reserves the final waypoints for lookahead.
    ds = 0.1
    preview = task.waypoint_count * task.waypoint_spacing
    finish_s = None
    duration = 12.
    if args.course == "figure5":
        if __package__:
            from .course import build_course
        else:
            from course import build_course
        course = build_course(preview)
        path = course.path
        finish_s = course.lap_length
        duration = 2 * finish_s / args.speed
    else:
        path = integrate(torch.zeros(1, round((15.0 + preview) / ds) + 1, dtype=torch.float64), ds)
    timings = []

    def step(obs, state):
        start = perf_counter_ns()
        command = policy(obs, state)
        timings.append((perf_counter_ns() - start) / 1e6)
        return command

    reset = dict(v_max=args.speed, v0=args.speed, phi0=0., phidot0=0.)
    roll = path_rollout(sim, task, path, step, reset,
                        dt, setup_data["pd"], duration=duration, record=True, finish_s=finish_s)
    if not all(np.isfinite(roll[k]).all() for k in ("xy", "e_y", "v", "action")):
        raise RuntimeError("Non-finite rollout")
    with (outdir / "trajectory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s","rear_x_m","rear_y_m","speed_m_s","lateral_error_m","roll_rad",
                         "next_steer_action","next_speed_action",f"{role}_ms"] + (["progress_m"] if finish_s else []))
        for i, t in enumerate(roll["t"]):
            controls = [*roll["action"][i], timings[i]] if i < len(timings) else ["", "", ""]
            writer.writerow([t, *roll["xy"][i], roll["v"][i], roll["e_y"][i], roll["x"][i, 0], *controls]
                            + ([roll["s"][i]] if finish_s else []))
    status = "terminated_by_task" if roll["fell"] else "path_end" if roll["path_end"] else "time_limit"
    reason = episode_record(roll, task, reset, None, dt)["fail_reason"]
    summary = dict(episode="straight_15m" if finish_s is None else "figure5", termination=status, checkpoint_sha256=info["sha256"],
                   controller=role, fail_reason=reason, roll_threshold_exceeded=bool(np.abs(roll["x"][:,0]).max() > task.fail_phi),
                   fall_threshold_rad=task.fail_phi,
                   device="cpu", threads=torch.get_num_threads(), machine=platform.machine(),
                   torch=torch.__version__, mujoco=mujoco.__version__, noise_seed=1000 if role == "student" else None,
                   initial_speed_and_cap_m_s=args.speed, mean_measured_speed_m_s=float(np.mean(roll["v"])),
                   step_s=dt, simulation_s=roll["length_s"], progress_m=roll["distance"],
                   mean_abs_lateral_error_m=float(np.abs(roll["e_y"]).mean()),
                   max_abs_lateral_error_m=float(np.abs(roll["e_y"]).max()),
                   control_calls=len(timings), first_call_ms=timings[0],
                   timing_scope=timing_scope)
    summary[f"p95_{role}_ms"] = float(np.percentile(timings[1:],95)) if len(timings)>1 else None
    if finish_s is not None:
        section = np.searchsorted(course.boundaries[1:], roll["distance"], side="right")
        summary.update(lap_length_m=finish_s, last_section=course.sections[min(section, len(course.sections)-1)])
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary))
    if status != "path_end":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
