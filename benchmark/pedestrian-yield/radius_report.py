"""Summarize matched CPU runs for the full pedestrian selector-radius comparison."""
import csv
from collections import Counter
from statistics import mean, median

import numpy as np

from bicycle_il.planner.evaluate import group_bootstrap_ci
from .full_radius import OUT, save


def mode_stats(rows):
    finite_gaps = [r["min_ped_m"] for r in rows if r["min_ped_m"] is not None]
    return dict(close=sum(r["collision_ped"] for r in rows),
                arrived=sum(r["arrived"] for r in rows),
                falls=sum(r["fail_reason"] == "넘어짐" for r in rows),
                failure_reasons=dict(Counter(r["fail_reason"] for r in rows if r["fail_reason"])),
                timeouts=sum(r["timeout"] for r in rows),
                first_near_on_approach=sum(r.get("approach_at_event", False) for r in rows),
                finite_gaps=len(finite_gaps),
                median_min_ped_m=median(finite_gaps) if finite_gaps else None,
                p10_min_ped_m=float(np.quantile(finite_gaps, 0.1)) if finite_gaps else None,
                mean_off_map_fraction=mean(r["off_map_frac"] for r in rows))


def compare(pairs):
    baseline, radius = zip(*pairs)
    delta = np.array([int(b["collision_ped"]) - int(a["collision_ped"]) for a, b in pairs])
    times = [b["t_end"] - a["t_end"] for a, b in pairs if a["arrived"] and b["arrived"]]
    finite = [b["min_ped_m"] - a["min_ped_m"] for a, b in pairs
              if a["min_ped_m"] is not None and b["min_ped_m"] is not None]
    return dict(n=len(pairs), baseline=mode_stats(baseline), radius20=mode_stats(radius),
                resolved=int((delta < 0).sum()), introduced=int((delta > 0).sum()),
                both_near=sum(a["collision_ped"] and b["collision_ped"] for a,b in pairs),
                changed_episodes=sum(bool(r["selection_change_times"]) for r in radius),
                changed_replans=sum(len(r["selection_change_times"]) for r in radius),
                both_arrived=len(times), mean_extra_seconds=mean(times) if times else None,
                matched_finite_gaps=len(finite), median_paired_gap_delta_m=median(finite) if finite else None)


def create_report(rows, history, pilot_keys):
    by_id = {(r["key"], r["mode"]): r for r in rows}
    pairs = [(by_id[r["key"], "baseline"], by_id[r["key"], "radius20"]) for r in history]
    historical_close = {r["key"]: r["collision_ped"] for r in history}
    overall = compare(pairs)
    videos = sorted({a["video"] for a,b in pairs}, key=lambda v: int(v.removeprefix("video")))
    overall["by_video"] = {v: compare([(a,b) for a,b in pairs if a["video"] == v]) for v in videos}
    overall["previous_27"] = compare([(a,b) for a,b in pairs if a["key"] in pilot_keys])
    additional = [(a,b) for a,b in pairs if a["key"] not in pilot_keys]
    overall["additional_420"] = compare(additional)
    for group, stats in ((pairs, overall), (additional, overall["additional_420"])):
        delta = [int(b["collision_ped"]) - int(a["collision_ped"]) for a,b in group]
        _, lo, hi = group_bootstrap_ci(np.array(delta), np.array([a["video"] for a,b in group]), n_boot=10000, seed=0)
        stats["paired_proximity_rate_delta_pp"] = 100 * mean(delta)
        stats["video_bootstrap_ci95_pp"] = [100 * lo, 100 * hi]
        stats["distance_threshold_counts"] = {}
        for distance in (0.5, 0.6, 0.7):
            counts = {mode: sum(r["min_ped_m"] is not None and r["min_ped_m"] < distance for r in group_rows)
                      for mode, group_rows in zip(("baseline", "radius20"), zip(*group))}
            stats["distance_threshold_counts"][str(distance)] = counts
    overall["historical_near_agreement"] = sum(a["collision_ped"] == historical_close[a["key"]] for a,b in pairs)
    save(OUT / "summary.json", overall)
    with (OUT / "paired.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "video", "previous_27", "baseline_near", "radius20_near", "baseline_min_ped_m",
                         "radius20_min_ped_m", "baseline_arrived", "radius20_arrived", "baseline_failure",
                         "radius20_failure", "baseline_timeout", "radius20_timeout", "baseline_seconds", "radius20_seconds",
                         "changed_replans"])
        for a,b in pairs:
            writer.writerow([a["key"], a["video"], a["key"] in pilot_keys, a["collision_ped"], b["collision_ped"],
                             a["min_ped_m"], b["min_ped_m"], a["arrived"], b["arrived"], a["fail_reason"],
                             b["fail_reason"], a["timeout"], b["timeout"], a["t_end"], b["t_end"],
                             len(b["selection_change_times"])])
