"""Evaluate endpoint detours on new videos and replay four earlier baseline encounters."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import groupby

from .run import HERE, run_video, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("development", "confirmation", "lookback"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = HERE / "goal-approach"
    experiment = "lookback" if args.split == "lookback" else "approach"
    if experiment == "lookback":
        old = json.loads((HERE / "confirmation.json").read_text())
        entries = [r for r in old if r["mode"]=="baseline" and r.get("audit")=="no_clear_candidate"]
    else:
        with (out/"episodes.csv").open() as f:
            entries = [r for r in csv.DictReader(f) if r["split"]==args.split]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_video, (v,list(rows),experiment))
                for v,rows in groupby(entries, key=lambda r:r["video"])]
        results = []
        for job in as_completed(jobs):
            part = job.result()
            print(part[0]["video"], len(part), flush=True)
            results.extend(part)
    results.sort(key=lambda r:(r["key"],r["mode"]))
    if experiment == "lookback":
        expected = {r["key"]:r["first_near_s"] for r in entries}
        if expected != {r["key"]:r["first_near_s"] for r in results}:
            raise ValueError("First encounter times differ from the original CPU run")
    else:
        summary = summarize(results, entries, variant=experiment)
        for mode, stats in ((m,summary[m]) for m in ("baseline",experiment)):
            rows = [r for r in results if r["mode"] == mode]
            stats.pop("yield_episodes")
            stats.pop("yield_decisions")
            stats.update(triggers=sum(r["approach_triggers"] for r in rows),
                         detour_decisions=sum(r["detours"] for r in rows),
                         detour_episodes=sum(r["detours"]>0 for r in rows))
        (out/f"{args.split}-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    (out/f"{args.split}.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
