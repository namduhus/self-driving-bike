"""Paired CPU MuJoCo experiment. Pedestrian futures are accessed only in the post-run audit."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np

from bicycle_il.hier.scene import agents_at
from bicycle_il.rl.policy import verify_checkpoint
from scripts import closed_loop as loop

HERE = Path(__file__).resolve().parent


def audit(row, scene, hz, near, margin):
    record = row["record"]
    plans = record["plans"]
    result = dict(yield_decisions=sum(p.get("yielded", False) for p in plans))
    if not row["collision_ped"]:
        return result
    for t, center in zip(record["t"], record["center"]):
        xy, classes = agents_at(scene.index, row["m0"] + t*hz, row["k_ego"])
        if np.any(np.linalg.norm(xy[classes == 0] - center, axis=1) < near):
            break
    else:
        raise ValueError("Could not reproduce recorded proximity")
    # The loop applies the last decision strictly before this post-step measurement.
    current = next(p for p in reversed(plans) if p["t"] < t)
    earlier = max(0., t-1.)
    j = max(i for i,p in enumerate(plans) if p["t"] <= earlier)
    result.update(first_near_s=float(t), approach_at_event=current["stop"], audit_plan_s=plans[j]["t"])
    return result | audit_plan(row, scene, j, margin)


def audit_plan(row, scene, j, margin):
    plan = row["record"]["plans"][j]
    if plan["stop"]:
        return {"audit": "goal_approach"}
    samples = plan["samples"]
    gaps = np.full(len(samples), np.inf)
    # Same 3 s horizon as the online rule. Score against all replayed pedestrians, including new arrivals.
    for k in range(12):
        xy, classes = agents_at(scene.index, row["m0"]+j+k+1, row["k_ego"])
        people = xy[classes == 0]
        if len(people):
            d = np.linalg.norm(samples[:, k, None] - people[None], axis=-1)
            gaps = np.minimum(gaps, d.min(axis=1))
    actual = gaps[plan["rep"]]
    predicted = plan["predicted_ped_gap"]
    if not (gaps >= margin).any():
        kind = "no_clear_candidate"
    elif actual < margin and predicted >= margin:
        kind = "prediction_or_visibility"
    elif actual < margin:
        kind = "alternative_existed"
    else:
        kind = "selected_path_clear_on_grid"
    return dict(audit=kind, clear_candidates=int((gaps >= margin).sum()),
                         predicted_selected_m=float(predicted) if np.isfinite(predicted) else None,
                         replay_selected_m=float(actual) if np.isfinite(actual) else None,
                         original_fallback=plan["original_fallback"]) | (
                    {"clear_within_map_lean":int(((gaps >= margin) & plan["within_map_lean"]).sum())}
                    if "within_map_lean" in plan else {})


def run_video(job):
    video, entries, *options = job
    experiment = options[0] if options else "yield"
    cfg = loop.load_cfg("configs/mujoco.yaml")
    cfg["planner_device"] = "cpu"
    base = cfg["modes"]["kit_new"]
    cfg["modes"] = {"baseline": base}
    if experiment != "lookback":
        option = {"approach": {"approach_detour": True}, "yield": {"yield_trigger_m": 1.5},
                  "radius20": {"selector_ped_radius_m": 20.0}}[experiment]
        cfg["modes"][experiment] = base | {"loop": base["loop"] | option}
    checkpoint = cfg["student_checkpoint"]
    verify_checkpoint(checkpoint, **cfg["controller_cfg"]["student"]["expect"])
    keys = [r["key"] for r in entries]
    rows = loop.run_chunk((cfg, checkpoint, video, keys, set(keys)))
    scene = loop.load_scene(cfg, video)
    results = []
    for r in rows:
        if r["mode"] == "human":
            continue
        results.append({k:r[k] for k in ("key","video","mode","arrived","fell","fail_reason","timeout","t_end",
                                          "collision_ped","off_map_frac")} |
                       {"min_ped_m":r["min_dist_ped"] if np.isfinite(r["min_dist_ped"]) else None} |
                       audit(r, scene, cfg["loop"]["hz"], cfg["loop"]["collision_m"], cfg["loop"]["safe_m"]))
        if experiment == "radius20":
            plans = r["record"]["plans"]
            sensed = [p for p in plans if p.get("extra_pedestrians", 0)]
            results[-1].update(normal_replans=sum(not p["stop"] for p in plans),
                               replans_with_outer_ped=len(sensed),
                               selection_change_times=[p["t"] for p in sensed if p["rep"] != p["local_choice"]])
        if experiment == "approach":
            plans = r["record"]["plans"]
            results[-1].update(approach_triggers=sum(p.get("approach_trigger",False) for p in plans),
                               detours=sum(p.get("approach_detour",False) for p in plans))
        if experiment == "lookback":
            plans = r["record"]["plans"]
            t = results[-1]["first_near_s"]
            results[-1]["lookback"] = []
            for lead in (2.,3.):
                # First available replan at/after t-lead keeps the event inside the next 3 s.
                j = next(i for i,p in enumerate(plans) if p["t"] >= t-lead-1e-9)
                diag = audit_plan(r,scene,j,cfg["loop"]["safe_m"])
                results[-1]["lookback"].append(dict(actual_lead_s=t-plans[j]["t"], requested_s=lead, **diag))
    return results


def summarize(results, entries, variant="yield"):
    historical_file = Path("benchmark/pedestrian-yield/reference_episodes.json")
    historical = {r["key"]:r for r in json.loads(historical_file.read_text())["episodes"] if r["mode"] == "kit_new"}
    by_id = {(r["key"],r["mode"]):r for r in results}
    pairs = [(by_id[e["key"],"baseline"], by_id[e["key"],variant]) for e in entries]
    if len(results) != 2*len(pairs) or len(by_id) != len(results):
        raise ValueError("Incomplete or duplicate paired results")
    summary = {}
    for mode in ("baseline", variant):
        rows = [r for r in results if r["mode"] == mode]
        summary[mode] = dict(
            episodes=len(rows), close=sum(r["collision_ped"] for r in rows),
            arrived=sum(r["arrived"] for r in rows), falls=sum(r["fail_reason"]=="넘어짐" for r in rows),
            task_terminations=sum(r["fell"] for r in rows), timeouts=sum(r["timeout"] for r in rows),
            mean_off_map_fraction=float(np.mean([r["off_map_frac"] for r in rows])),
            yield_episodes=sum(r["yield_decisions"] > 0 for r in rows),
            yield_decisions=sum(r["yield_decisions"] for r in rows),
            first_encounter_audit=dict(Counter(r["audit"] for r in rows if r["collision_ped"])),
            first_encounter_during_approach=sum(r.get("approach_at_event",False) for r in rows))
    times = [b["t_end"]-a["t_end"] for a,b in pairs if a["arrived"] and b["arrived"]]
    summary["paired"] = dict(resolved=sum(a["collision_ped"] and not b["collision_ped"] for a,b in pairs),
                             introduced=sum(not a["collision_ped"] and b["collision_ped"] for a,b in pairs),
                             both_arrived=len(times), mean_extra_seconds=float(np.mean(times)) if times else None,
                             historical_near_agreement=sum(historical[a["key"]]["collision_ped"]==a["collision_ped"]
                                                           for a,b in pairs))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development","confirmation"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with (HERE/"episodes.csv").open() as f:
        entries = [r for r in csv.DictReader(f) if r["split"] == args.split]
    jobs = [(video,list(rows)) for video,rows in groupby(entries,key=lambda r:r["video"])]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(run_video,jobs):
            results.extend(batch)
            print(batch[0]["video"], len(batch), flush=True)
    write_summary = summarize(results, entries)
    (HERE/f"{args.split}-summary.json").write_text(json.dumps(write_summary, indent=2)+"\n")
    (HERE/f"{args.split}.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
