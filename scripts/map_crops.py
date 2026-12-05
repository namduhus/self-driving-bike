from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from bicycle_il import plotting as P
from bicycle_il.data.maps import GridMap, count_grid, crop_ego, ego_points, occupancy_from_counts
from bicycle_il.data.sdd import load_sdd
from bicycle_il.planner.evaluate import off_map_fraction
from bicycle_il.runlog import make_run_dir, save_metrics

plt = P.plt


def sdd_crops(cfg: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    d, wc, mc = cfg["data"], cfg["windows"], cfg["map"]
    out = Path(wc["output_dir"])
    win = dict(np.load(out / "windows.npz"))
    meta = json.loads((out / "meta.json").read_text())
    with open(d["scales"]) as f:
        scales = yaml.safe_load(f)
    fps, hz = float(d["fps"]), float(wc["hz"])
    tracks = load_sdd(d["root"], scales, d["exclude"], int(d["max_gap_frames"]))
    by_video: dict[str, list] = {}
    for t in tracks:
        by_video.setdefault(f"{t.scene}/{t.video}", []).append(t)
    cr = mc["crop"]
    pts = ego_points(cr["front_m"], cr["back_m"], cr["side_m"], tuple(cr["hw"]))
    n = len(win["m0"])
    crops = np.zeros((n, *cr["hw"]), dtype=np.uint8)
    valid = np.zeros(n, dtype=bool)
    stats = {"straddle_dropped": 0}
    for vi, v in enumerate(meta["videos"]):
        sel = np.flatnonzero(win["video"] == vi)
        if len(sel) == 0:
            continue
        scene, video = v.split("/")
        s = float(scales[scene][video]["scale"])
        wpx, hpx = Image.open(Path(d["root"]) / scene / video / "reference.jpg").size
        W, H = wpx * s, hpx * s
        ts = by_video[v]
        times = np.concatenate([t.frame * hz / fps for t in ts])
        cut = float(np.median(times))
        half_pts = {h: [] for h in ("early", "late")}
        for t in ts:
            m = t.frame * hz / fps
            half_pts["early"].append(t.xy[m < cut])
            half_pts["late"].append(t.xy[m >= cut])
        counts = {h: count_grid(np.concatenate(p), W, H, mc["res_m"]) for h, p in half_pts.items()}
        by_id = {}
        for t in ts:
            by_id.setdefault(t.track_id, []).append(t)
        cache: dict[tuple[str, int], GridMap] = {}
        for k in sel:
            m0, tid = int(win["m0"][k]), int(win["track_id"][k])
            lo, hi = m0 - wc["past"] + 1, m0 + wc["future"]
            if lo >= cut:
                use = "early"
            elif hi < cut:
                use = "late"
            else:
                stats["straddle_dropped"] += 1
                continue
            key = (use, tid)
            if key not in cache:
                own = [t.xy[(t.frame * hz / fps < cut) == (use == "early")] for t in by_id[tid]]
                own = np.concatenate(own) if own else np.zeros((0, 2))
                cache[key] = occupancy_from_counts(counts[use] - count_grid(own, W, H, mc["res_m"]), H, mc["res_m"], mc["dilate_m"])
            x, y, psi = win["pose"][k]
            crops[k] = crop_ego(cache[key], np.array([x, y]), float(psi), pts)
            valid[k] = True
    return crops, valid, stats


def ctv_crops(cfg: dict, sdd_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    win = dict(np.load(Path(cfg["output_dir"]) / "windows.npz"))
    W, H = cfg["data"]["area_extent_m"]
    res = sdd_cfg["map"]["res_m"]
    gm = GridMap(np.ones((int(np.ceil(H / res)), int(np.ceil(W / res))), dtype=np.uint8), 0.0, -H, res)
    cr = sdd_cfg["map"]["crop"]
    pts = ego_points(cr["front_m"], cr["back_m"], cr["side_m"], tuple(cr["hw"]))
    crops = np.stack([crop_ego(gm, p[:2], float(p[2]), pts) for p in win["pose"]])
    return crops, np.ones(len(crops), dtype=bool)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdd-config", default="configs/sdd.yaml")
    ap.add_argument("--ctv-config", default="configs/ctv.yaml")
    args = ap.parse_args()
    with open(args.sdd_config) as f:
        sdd_cfg = yaml.safe_load(f)
    with open(args.ctv_config) as f:
        ctv_cfg = yaml.safe_load(f)
    t0 = time.time()
    P.setup()
    run = make_run_dir("preparation", "map_crops", {"sdd": sdd_cfg, "ctv": ctv_cfg})
    cr = sdd_cfg["map"]["crop"]
    metrics = {}
    for name, (crops, valid, extra), out in (
            ("sdd", sdd_crops(sdd_cfg), Path(sdd_cfg["windows"]["output_dir"])),
            ("ctv", (*ctv_crops(ctv_cfg, sdd_cfg), {}), Path(ctv_cfg["output_dir"]))):
        win = dict(np.load(out / "windows.npz"))
        np.savez_compressed(out / "map_crops.npz", crops=crops, valid=valid)
        f = win["feasible"] & valid
        off = off_map_fraction(win["future"][f], crops[f], cr["front_m"], cr["back_m"], cr["side_m"])
        metrics[name] = {"windows": int(len(valid)), "valid": int(valid.sum()), "valid_feasible": int(f.sum()), **extra,
                         "gt_future_off_map_mean": float(off.mean()), "gt_future_any_off_map": float(np.mean(off > 0))}
        print(f"[{name}] window {len(valid)}, 지도 있음 {int(valid.sum())} (실행 가능 {int(f.sum())}) {extra}  "
              f"정답 미래 점이 불가능 칸 {off.mean():.3f}, 그런 점이 하나라도 있는 window {np.mean(off > 0):.3f}", flush=True)
        if name == "sdd":
            plot_examples(win, crops, f, cr, run / "figures" / "examples.png")
    save_metrics(run, metrics | {"wall_time_s": time.time() - t0})
    print(run)


def plot_examples(win, crops, f, cr, path) -> None:
    idx = np.flatnonzero(f)[:: max(1, int(f.sum()) // 8)][:8]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
    for ax, k in zip(axes.flat, idx):
        ax.imshow(crops[k].T, origin="lower", cmap="Greys_r", vmin=0, vmax=1,
                  extent=(-cr["back_m"], cr["front_m"], -cr["side_m"], cr["side_m"]))
        ax.plot(win["past"][k, :, 0], win["past"][k, :, 1], color=P.SERIES[3], lw=1.5)
        ax.plot(win["future"][k, :, 0], win["future"][k, :, 1], color=P.SERIES[1], lw=1.8)
        ax.set_title(f"window {k}", fontsize=9, loc="left")
    fig.suptitle("SDD 지도 조각 (흰색 = 주행 가능, 반대쪽 절반 시간 궤적·자기 궤적 제외), 노랑 = 과거, 주황 = 실제 미래", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
