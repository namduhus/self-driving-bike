"""Run the fixed 10–20 m pedestrian selector experiment on CPU MuJoCo."""
import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from .run import HERE, run_video, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = HERE / "extended-radius"
    with (out / "episodes.csv").open() as f:
        manifest = list(csv.DictReader(f))
    videos = defaultdict(list)
    for row in manifest:
        videos[row["video"]].append(row)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_video, (video, entries, "radius20")) for video, entries in videos.items()]
        for job in as_completed(jobs):
            rows = job.result()
            results.extend(rows)
            print(rows[0]["video"], len(rows), flush=True)
    results.sort(key=lambda r: (r["key"], r["mode"]))
    summary = {}
    for split in ("diagnostic", "confirmation"):
        entries = [r for r in manifest if r["split"] == split]
        keys = {r["key"] for r in entries}
        rows = [r for r in results if r["key"] in keys]
        stats = summarize(rows, entries, variant="radius20")
        for mode in ("baseline", "radius20"):
            mode_stats = stats[mode]
            mode_stats.pop("yield_episodes")
            mode_stats.pop("yield_decisions")
            group = [r for r in rows if r["mode"] == mode]
            mode_stats.update(changed_episodes=sum(bool(r["selection_change_times"]) for r in group),
                              changed_replans=sum(len(r["selection_change_times"]) for r in group),
                              normal_replans=sum(r["normal_replans"] for r in group),
                              replans_with_outer_ped=sum(r["replans_with_outer_ped"] for r in group))
        summary[split] = stats
    (out / "episodes.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
