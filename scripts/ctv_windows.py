from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from bicycle_il import plotting as P
from bicycle_il.data.ctv import PX_PER_M, load_ctv, scenario_code
from bicycle_il.data.sdd import LABELS, chord_speed, kinematics, odd_window
from bicycle_il.data.windows import VideoIndex, WindowSpec, make_windows, sample_track, stack
from bicycle_il.runlog import collect_env, make_run_dir, save_metrics

plt = P.plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ctv.yaml")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    with open(cfg["sdd_config"]) as f:
        sdd_cfg = yaml.safe_load(f)
    cfg["sdd"] = {k: sdd_cfg[k] for k in ("smoothing", "quality", "feasibility", "windows")}
    t0 = time.time()
    P.setup()
    plt.rcParams["axes.unicode_minus"] = False
    d, sm = cfg["data"], cfg["sdd"]["smoothing"]
    fps = float(d["fps"])
    index = Path(d["scenario_index"])
    names = json.loads(index.read_text()) if index.is_file() else {}
    tracks = load_ctv(d["root"], int(d["max_gap_frames"]))
    run = make_run_dir("preparation", cfg["name"], cfg, seed=cfg["sdd"]["windows"]["seed"])
    print(f"[run] {run}  track 구간 {len(tracks)}개")

    # 1·2. 점검
    W, H = d["area_extent_m"]
    span = max(1, int(round(cfg["sdd"]["quality"]["id_switch_span_s"] * fps)))
    check = {}
    for i, name in enumerate(LABELS):
        ts = [t for t in tracks if t.label == i]
        if not ts:
            continue
        xy = np.concatenate([t.xy for t in ts])
        outside = float(np.mean((xy[:, 0] < 0) | (xy[:, 0] > W) | (xy[:, 1] > 0) | (xy[:, 1] < -H)))
        lim = cfg["sdd"]["quality"]["id_switch_speed_m_s"][name]
        jumps = sum(1 for t in ts if len(t) > span and chord_speed(t, fps, span).max() > lim)
        resid = {}
        for ws in (0.5, 1.0):
            w = odd_window(ws, fps)
            r = [np.linalg.norm(t.xy - kinematics(t.xy, fps, w, sm["order"], sm["min_speed_m_s"]).xy, axis=-1)
                 for t in ts if len(t) >= w]
            resid[f"{ws:g}s"] = float(np.median(np.concatenate(r))) if r else None
        dur = np.array([len(t) / fps for t in ts])
        check[name] = {"segments": len(ts), "duration_s_median": float(np.median(dur)), "total_min": float(dur.sum() / 60),
                       "outside_area_fraction": outside, "id_jump_suspect": jumps, "smoothing_residual_median_m": resid}
        print(f"[점검] {name:10s} 구간 {len(ts):5d}  길이 중앙 {np.median(dur):5.1f} s  배경 밖 {outside:.3f}  "
              f"순간 이동 의심 {jumps}  평활 잔차 중앙 0.5 s {resid['0.5s']:.3f} / 1 s {resid['1s']:.3f} m")

    # 3. window (클립 = 영상 단위)
    wc = cfg["sdd"]["windows"]
    spec = WindowSpec.from_config(wc, cfg["sdd"]["feasibility"])
    w_main = odd_window(sm["window_s"], fps)
    rng = np.random.default_rng(wc["seed"])
    by_clip: dict[str, list] = {}
    for t in tracks:
        kin = kinematics(t.xy, fps, w_main, sm["order"], sm["min_speed_m_s"]) if len(t) >= w_main else None
        s = sample_track(t, fps, spec.hz, kin)
        if s is not None:
            by_clip.setdefault(f"{t.scene}/{t.video}", []).append(s)
    clips = sorted(by_clip)
    wins, clip_of, tid_of = [], [], []
    for ci, c in enumerate(clips):
        idx = VideoIndex(by_clip[c])
        for k, s in enumerate(idx.samples):
            if s.track.label != LABELS.index("Biker") or not np.isfinite(s.heading).any():
                continue
            ws = make_windows(s, k, idx, spec, rng)
            wins += ws
            clip_of += [ci] * len(ws)
            tid_of += [s.track.track_id] * len(ws)
    data = stack(wins)
    data["video"], data["track_id"] = np.array(clip_of), np.array(tid_of)
    codes = np.array([scenario_code(clips[i].split("/")[1]) for i in data["video"]])
    feas, inter = data["feasible"], data["interaction"]
    groups = sorted({c[:2] for c in codes})
    per_group = {g: {"windows": int((np.char.startswith(codes, g)).sum()),
                     "feasible": int((np.char.startswith(codes, g) & feas).sum()),
                     "interaction_feasible": int((np.char.startswith(codes, g) & feas & inter).sum())} for g in groups}
    summary = {"windows": len(wins), "feasible": int(feas.sum()), "interaction_feasible_fraction": float(inter[feas].mean()),
               "per_group": per_group}
    print(f"[window] 전체 {len(wins)}, 실행 가능 {int(feas.sum())}, 실행 가능 중 상호작용 {summary['interaction_feasible_fraction']:.3f}")
    for g, r in per_group.items():
        print(f"   {g} {names.get(next((c for c in names if c.startswith(g)), ''), {}).get('group', '')[:40]:40s} "
              f"window {r['windows']:5d}  실행 가능 {r['feasible']:5d}  그중 상호작용 {r['interaction_feasible']:4d}")

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "windows.npz", **data, scenario=codes)
    (out / "meta.json").write_text(json.dumps({"videos": clips, "labels": LABELS, "config": cfg, "env": collect_env(seed=wc["seed"]),
                                               "source": "CTV-Dataset v2.0, CC BY 4.0, doi:10.1109/ITSC57777.2023.10422465",
                                               "summary": summary}, ensure_ascii=False, indent=2))
    plot_overlay(tracks, Path(d["root"]), run / "figures" / "overlay.png")
    plot_scenarios(data, codes, names, run / "figures" / "scenarios.png")
    save_metrics(run, {"check": check, "windows": summary, "processed": str(out), "wall_time_s": time.time() - t0})
    print(run)


def plot_overlay(tracks, root, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.6))
    for ax, area in zip(axes, ("area1", "area2")):
        img = np.asarray(Image.open(root / "transformed" / area / f"bg_{area}.jpg"))
        h, w = img.shape[:2]
        ax.imshow(img, extent=(0, w / PX_PER_M, -h / PX_PER_M, 0))
        for t in tracks:
            if t.scene == area:
                ax.plot(t.xy[:, 0], t.xy[:, 1], lw=0.4, alpha=0.5,
                        color={0: P.SERIES[2], 1: P.SERIES[1], 4: P.SERIES[0]}.get(t.label, P.TEXT_SECONDARY))
        ax.set_xlim(0, w / PX_PER_M)
        ax.set_ylim(-h / PX_PER_M, 0)
        ax.set_title(f"{area}: 주황 = 자전거, 초록 = 보행자, 파랑 = 차", fontsize=10, loc="left")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_scenarios(data, codes, names, path) -> None:
    """자전거-보행자 시나리오(P2) 몇 개의 실제 미래 경로 (ego frame)."""
    sel = sorted({c for c in codes if c.startswith("P2")})[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.flat, sel):
        m = (codes == c) & data["feasible"]
        for k in np.flatnonzero(m)[:60]:
            ax.plot(data["future"][k, :, 0], data["future"][k, :, 1], lw=0.6, color=P.SERIES[0], alpha=0.6)
            ped = data["nb_mask"][k] & (data["nb_class"][k] == 0)
            p = data["nb_past"][k][ped][:, -1]
            ax.scatter(p[:, 0], p[:, 1], s=4, color=P.SERIES[2])
        ax.set_aspect("equal")
        ax.set_xlim(-2, 20)
        ax.set_ylim(-8, 8)
        n = names.get(c, {})
        ax.set_title(f"{c}: {n.get('scenario', '')[:38]}\n(실행 가능 {int(m.sum())}개)", fontsize=9, loc="left")
        P.style_axes(ax)
    fig.suptitle("CTV 자전거-보행자 시나리오: 실제 미래 5 s (파랑)와 현재 보행자 위치 (초록), ego frame", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
