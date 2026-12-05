"""Replay the previously identified encounters and attribute candidate failures and forecast errors."""
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bicycle_il.hier.interface import ego_to_world, predict_cv
from bicycle_il.hier.scene import planner_window
from bicycle_il.rl.policy import verify_checkpoint
from scripts import closed_loop as loop
from .run import HERE, audit, audit_plan

OUT = HERE / "goal-approach"


def pedestrian_forecasts(row, scene, spec, j, steps):
    """Compare the selected path with track-matched predictions and recorded pedestrian positions."""
    plan = row["record"]["plans"][j]
    m = row["m0"] + j
    center, psi = plan["center"], plan["psi"]
    # Only the neighbor part of this reconstructed input is used.
    win = planner_window(scene.index, row["k_ego"], m, np.repeat(center[None], spec.past, axis=0),
                         center, psi, 0., 0., plan["goal"], spec, include_neighbor_keys=True)
    pred, ok = predict_cv(win["nb_past"], win["nb_past_valid"], win["nb_mask"], spec.hz, steps)
    pred = ego_to_world(pred, center, psi)
    selected = plan["samples"][plan["rep"], :steps]
    predictions = {int(k): pred[i] for i, k in enumerate(win["neighbor_keys"])
                   if ok[i] and win["nb_class"][i] == 0}
    pred_min = min((np.linalg.norm(selected - path, axis=1).min() for path in predictions.values()),
                   default=np.inf)
    np.testing.assert_allclose(pred_min, plan["predicted_ped_gap"], atol=2e-5)
    future = m + np.arange(1, steps + 1)
    future_keys = set().union(*(scene.index.at(t)[0] for t in future))
    comparisons = []
    for k in sorted(future_keys):
        sample = scene.index.samples[k]
        if sample.track.label != 0:
            continue
        xy, valid = scene.index.positions(k, future)
        gaps = np.where(valid, np.linalg.norm(selected - xy, axis=1), np.inf)
        at = int(np.argmin(gaps))
        result = dict(track_id=int(sample.track.track_id), segment_index=int(k),
                      closest_after_s=(at + 1) / spec.hz, recorded_gap_m=float(gaps[at]))
        if k in predictions:
            path = predictions[k]
            result.update(source="observed", predicted_gap_at_closest_m=float(np.linalg.norm(selected[at]-path[at])),
                          position_error_at_closest_m=float(np.linalg.norm(path[at]-xy[at])))
        elif m < sample.m[0]:
            result["source"] = "later_track_segment"
        elif np.linalg.norm(center - sample.xy[m-sample.m[0]]) > spec.radius:
            result["source"] = "outside_radius"
        else:
            result["source"] = "outside_neighbor_limit"
        comparisons.append(result)
    return sorted(comparisons, key=lambda p: p["recorded_gap_m"])


def diagnose_video(job):
    (mode, video), previous = job
    cfg = loop.load_cfg("configs/mujoco.yaml")
    cfg["planner_device"] = "cpu"
    base = cfg["modes"]["kit_new"]
    cfg["modes"] = {"replay": base | {"loop": base["loop"] | {"approach_detour": mode == "approach"}}}
    checkpoint = cfg["student_checkpoint"]
    verify_checkpoint(checkpoint, **cfg["controller_cfg"]["student"]["expect"])
    refs = {r["key"]: r for r in previous}
    rows = loop.run_chunk((cfg, checkpoint, video, list(refs), set(refs)))
    scene, spec = loop.load_scene(cfg, video), loop.window_spec(cfg)
    hz, margin = spec.hz, cfg["loop"]["safe_m"]
    steps = round(hz * cfg["loop"]["clear_horizon_s"])
    reports = []
    for row in rows:
        if row["mode"] != "replay":
            continue
        reference = refs[row["key"]]
        result = audit(row, scene, hz, cfg["loop"]["collision_m"], margin)
        first = result["first_near_s"]
        np.testing.assert_allclose([first, row["min_dist_ped"], row["t_end"]],
                                   [reference["first_near_s"], reference["min_ped_m"], reference["t_end"]],
                                   atol=1e-8, rtol=0)
        plans = row["record"]["plans"]
        report = dict(key=row["key"], mode=mode, first_near_s=first)
        if mode == "approach":
            events = [dict(t=p["t"], before_first_near=p["t"] < first, **p["candidate_audit"])
                      for p in plans if p.get("approach_trigger")]
            if (len(events), sum(bool(p["eligible"]) for p in events)) != (
                    reference["approach_triggers"], reference["detours"]):
                raise ValueError(f"Detour decisions changed for {row['key']}")
            report["triggers"] = events
        else:
            history = []
            for j, plan in enumerate(plans):
                if first - 3. - 1e-9 <= plan["t"] < first and not plan["stop"]:
                    people = pedestrian_forecasts(row, scene, spec, j, steps)
                    counts = audit_plan(row, scene, j, margin)
                    np.testing.assert_allclose(people[0]["recorded_gap_m"], counts["replay_selected_m"])
                    history.append(dict(plan_s=plan["t"], lead_s=first-plan["t"],
                                        clear_within_map_lean=counts["clear_within_map_lean"],
                                        predicted_selected_m=counts["predicted_selected_m"],
                                        pedestrians=people))
            report["replans"] = history
        reports.append(report)
    if {r["key"] for r in reports} != set(refs):
        raise ValueError(f"Missing replay for {video}")
    return reports


def main():
    jobs = defaultdict(list)
    for r in json.loads((OUT / "confirmation.json").read_text()):
        if r["mode"] == "approach" and r.get("approach_at_event"):
            jobs["approach", r["video"]].append(r)
    for r in json.loads((OUT / "lookback.json").read_text()):
        if r["first_near_s"] >= 3:
            jobs["baseline", r["video"]].append(r)
    with ProcessPoolExecutor(max_workers=3) as pool:
        reports = [r for batch in pool.map(diagnose_video, jobs.items()) for r in batch]
    (OUT / "encounter-diagnostics.json").write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
