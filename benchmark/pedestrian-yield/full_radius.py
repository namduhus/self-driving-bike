"""Complete the fixed 447-episode CPU radius comparison, with resumable paired batches."""
import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .run import HERE, run_video

HISTORICAL = Path("benchmark/pedestrian-yield/reference_episodes.json")
PILOT = HERE / "extended-radius/episodes.json"
OUT = HERE / "extended-radius/full"
CACHE = Path("outputs/benchmark/pedestrian-radius20-full-v1")
MODES = ("baseline", "radius20")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check_pairs(rows, keys):
    expected = {(key, mode) for key in keys for mode in MODES}
    if len(rows) != len(expected) or {(r["key"], r["mode"]) for r in rows} != expected:
        raise ValueError("Missing or duplicate episode/mode in paired results")
    for row in rows:
        gap = row["min_ped_m"]
        if row["collision_ped"] != (gap is not None and gap < 0.6):
            raise ValueError(f"Proximity flag and minimum distance disagree: {row['key']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    history = [r for r in read(HISTORICAL)["episodes"] if r["mode"] == "kit_new"]
    population = {r["key"] for r in history}
    if len(population) != 447 or len(history) != 447:
        raise ValueError("Unexpected historical evaluation population")
    results = read(PILOT)
    pilot_keys = {r["key"] for r in results}
    check_pairs(results, pilot_keys)
    if len(pilot_keys) != 27 or not pilot_keys <= population:
        raise ValueError("Unexpected pilot keys")
    groups = defaultdict(list)
    for row in history:
        if row["key"] not in pilot_keys:
            groups[row["video"]].append(row["key"])
    pending = []
    for video, keys in sorted(groups.items()):
        keys.sort()
        for start in range(0, len(keys), 3):
            batch = keys[start:start + 3]
            digest = hashlib.sha256("\n".join(batch).encode()).hexdigest()[:16]
            path = CACHE / video / f"{digest}.json"
            if path.exists():
                rows = read(path)
                check_pairs(rows, batch)
                results.extend(rows)
            else:
                pending.append((video, batch, path))
    print(f"Ready: {len(results)//2}/447 pairs", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_video, (video, [{"key": k} for k in batch], "radius20")):
                (batch, path) for video, batch, path in pending}
        for job in as_completed(jobs):
            batch, path = jobs[job]
            rows = job.result()
            check_pairs(rows, batch)
            save(path, rows)
            results.extend(rows)
            print(f"{len(results)//2}/447 pairs ({path.parent.name})", flush=True)
    check_pairs(results, population)
    results.sort(key=lambda r: (r["key"], r["mode"]))
    save(OUT / "episodes.json", results)
    from .radius_report import create_report
    create_report(results, history, pilot_keys)


if __name__ == "__main__":
    main()
