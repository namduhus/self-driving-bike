from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from bicycle_il import plotting as P
from bicycle_il.data.maps import build_occupancy
from bicycle_il.data.sdd import LABELS, kinematics, load_sdd, odd_window
from bicycle_il.data.windows import VideoIndex, WindowSpec, make_windows, sample_track, stack
from bicycle_il.runlog import collect_env, make_run_dir, save_metrics

plt = P.plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sdd.yaml")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg["name"] = "sdd_windows"
    t0 = time.time()
    P.setup()
    plt.rcParams["axes.unicode_minus"] = False
    d, sm, wc, mc = cfg["data"], cfg["smoothing"], cfg["windows"], cfg["map"]
    with open(d["scales"]) as f:
        scales = yaml.safe_load(f)
    fps = float(d["fps"])
    spec = WindowSpec.from_config(wc, cfg["feasibility"])
    tracks = load_sdd(d["root"], scales, d["exclude"], int(d["max_gap_frames"]))
    run = make_run_dir(cfg.get("stage", "preparation"), cfg["name"], cfg, seed=wc["seed"])
    print(f"[run] {run}  track 구간 {len(tracks)}개")

    # 1. 평활 + 4 Hz 재표본, 영상별 색인
    w = odd_window(sm["window_s"], fps)
    by_video: dict[str, list] = {}
    for t in tracks:
        kin = kinematics(t.xy, fps, w, sm["order"], sm["min_speed_m_s"]) if len(t) >= w else None
        s = sample_track(t, fps, spec.hz, kin)
        if s is not None:
            by_video.setdefault(f"{t.scene}/{t.video}", []).append(s)
    print(f"[sample] {sum(len(v) for v in by_video.values())} 표본 track, {time.time() - t0:.0f} s")

    # 2. window
    rng = np.random.default_rng(wc["seed"])
    wins, vid_of, tid_of = [], [], []
    funnel = {"biker_segments": 0, "biker_segments_smoothed": 0, "windows": 0}
    videos = sorted(by_video)
    for vi, v in enumerate(videos):
        idx = VideoIndex(by_video[v])
        for k, s in enumerate(idx.samples):
            if s.track.label != 1:
                continue
            funnel["biker_segments"] += 1
            if not np.isfinite(s.heading).any():
                continue
            funnel["biker_segments_smoothed"] += 1
            ws = make_windows(s, k, idx, spec, rng)
            wins += ws
            vid_of += [vi] * len(ws)
            tid_of += [s.track.track_id] * len(ws)
    data = stack(wins)
    data["video"] = np.array(vid_of)
    data["track_id"] = np.array(tid_of)
    n = len(wins)
    feas, inter = data["feasible"], data["interaction"]
    funnel |= {"windows": n, "feasible": int(feas.sum())}
    scene_of = np.array([videos[i].split("/")[0] for i in data["video"]])
    per_scene = {sc: {"windows": int((scene_of == sc).sum()), "feasible": int(((scene_of == sc) & feas).sum()),
                      "interaction_feasible": int(((scene_of == sc) & feas & inter).sum())} for sc in sorted(set(scene_of))}
    print(f"[funnel] {funnel}")
    for sc, r in per_scene.items():
        print(f"   {sc:12s} window {r['windows']:6d}  실행 가능 {r['feasible']:6d}  그중 상호작용 {r['interaction_feasible']:5d}")

    # 3. D
    d_all = data["min_ped_dist"]
    D = {"interaction_fraction_all": float(inter.mean()), "interaction_fraction_feasible": float(inter[feas].mean()),
         "min_ped_dist_m_feasible": {f"p{p}": float(np.percentile(d_all[feas & np.isfinite(d_all)], p)) for p in (5, 25, 50)},
         "no_pedestrian_nearby_fraction_feasible": float(np.mean(~np.isfinite(d_all[feas])))}
    print(f"[D] 상호작용 window 비율: 전체 {D['interaction_fraction_all']:.3f}, 실행 가능 중 {D['interaction_fraction_feasible']:.3f}")

    # 4. G: 지도 품질 (앞 50%로 만들고 뒤 50%로 잰다)
    G = {"videos": {}}
    bad_all, n_all = 0, 0
    maps_for_fig = {}
    for v in videos:
        scene, video = v.split("/")
        s_scale = float(scales[scene][video]["scale"])
        wpx, hpx = Image.open(Path(d["root"]) / scene / video / "reference.jpg").size
        samples = by_video[v]
        m_all = np.concatenate([s.m for s in samples])
        m_cut = np.quantile(m_all, mc["quality_build_fraction"])
        build = np.concatenate([s.track.xy[s.track.frame * spec.hz / fps < m_cut] for s in samples])
        gm = build_occupancy(build, wpx * s_scale, hpx * s_scale, mc["res_m"], mc["dilate_m"])
        test_pts = np.concatenate([s.xy[s.m >= m_cut] for s in samples if s.track.label == 1] or [np.zeros((0, 2))])
        bad = int((gm.lookup(test_pts) == 0).sum()) if len(test_pts) else 0
        G["videos"][v] = {"biker_points": int(len(test_pts)), "off_map_fraction": bad / max(len(test_pts), 1),
                          "drivable_fraction_of_image": float(gm.grid.mean())}
        bad_all, n_all = bad_all + bad, n_all + len(test_pts)
        if v in ("deathCircle/video1", "little/video3"):
            maps_for_fig[v] = (gm, samples, s_scale, Path(d["root"]) / scene / video / "reference.jpg", m_cut)
    G["off_map_fraction_overall"] = bad_all / max(n_all, 1)
    print(f"[G] 통행 기록 지도: 뒤 50% 자전거 점이 불가능 칸에 떨어지는 비율 {G['off_map_fraction_overall']:.3f} "
          f"(최악 영상 {max(r['off_map_fraction'] for r in G['videos'].values()):.3f})")

    # 5. 판단 기준
    judge = {"data_sufficiency": {"value": int(feas.sum()), "criterion": ">= 5000", "pass": bool(feas.sum() >= 5000)},
             "interaction_sufficiency": {"value": D["interaction_fraction_feasible"], "criterion": ">= 0.10",
                                         "pass": bool(D["interaction_fraction_feasible"] >= 0.10)},
             "map_quality_traffic": {"value": G["off_map_fraction_overall"], "criterion": "<= 0.02",
                                     "pass": bool(G["off_map_fraction_overall"] <= 0.02)}}
    for k, r in judge.items():
        print(f"[판단] {k}: {r['value']:.4g} ({r['criterion']}) → {'통과' if r['pass'] else '미달'}")

    # 저장
    out = Path(wc["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "windows.npz", **data)
    (out / "meta.json").write_text(json.dumps({"videos": videos, "labels": LABELS, "config": cfg, "env": collect_env(seed=wc["seed"]),
                                               "funnel": funnel, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                                              ensure_ascii=False, indent=2))
    plot_funnel(funnel, per_scene, run / "figures" / "funnel.png")
    plot_interaction(data, feas, spec, run / "figures" / "interaction.png")
    plot_maps(maps_for_fig, spec, fps, run / "figures" / "map_overlay.png")
    save_metrics(run, {"funnel": funnel, "per_scene": per_scene, "interaction": D, "map_quality": G, "judgement": judge,
                       "processed": str(out), "wall_time_s": time.time() - t0})
    print(run)


def plot_funnel(funnel, per_scene, path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    keys = ["windows", "feasible"]
    ax[0].bar(["전체 window", "실행 가능"], [funnel[k] for k in keys], color=P.SERIES[0])
    ax[0].axhline(5000, color=P.TEXT_SECONDARY, ls="--", lw=1, label="충분성 기준 5,000")
    for i, k in enumerate(keys):
        ax[0].text(i, funnel[k], f"{funnel[k]:,}", ha="center", va="bottom", fontsize=9)
    ax[0].legend(frameon=False, fontsize=9)
    ax[0].set_title("자전거 학습 window 수 (stride 1 s)", fontsize=11, loc="left")
    sc = list(per_scene)
    ax[1].bar(sc, [per_scene[s]["feasible"] for s in sc], color=P.SERIES[0], label="실행 가능")
    ax[1].bar(sc, [per_scene[s]["interaction_feasible"] for s in sc], color=P.SERIES[1], label="그중 상호작용")
    ax[1].legend(frameon=False, fontsize=9)
    ax[1].set_title("장면별", fontsize=11, loc="left")
    ax[1].tick_params(axis="x", rotation=30)
    for a in ax:
        a.set_axisbelow(True)
        P.style_axes(a)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_interaction(data, feas, spec, path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    m = feas & data["interaction"]
    i = np.flatnonzero(m)[:: max(1, m.sum() // 400)]
    for k in i:
        ax[0].plot(data["future"][k, :, 0], data["future"][k, :, 1], color=P.SERIES[0], lw=0.4, alpha=0.4)
    ped = data["nb_mask"][i] & (data["nb_class"][i] == 0)
    pts = data["nb_past"][i][:, :, -1][ped]
    ax[0].scatter(pts[:, 0], pts[:, 1], s=2, color=P.SERIES[1], label="현재 보행자 위치")
    th = np.radians(np.linspace(-spec.sector_deg, spec.sector_deg, 30))
    ax[0].plot(np.r_[0, spec.sector_r * np.cos(th), 0], np.r_[0, spec.sector_r * np.sin(th), 0], color=P.TEXT_PRIMARY, lw=1)
    ax[0].set_aspect("equal")
    ax[0].set_xlim(-5, 25)
    ax[0].set_ylim(-12, 12)
    ax[0].set_xlabel("앞 (m)")
    ax[0].set_ylabel("왼쪽 (m)")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set_title("상호작용 window의 실제 미래 5 s (ego frame)", fontsize=11, loc="left")
    dmin = data["min_ped_dist"][feas]
    ax[1].hist(dmin[np.isfinite(dmin)], bins=np.linspace(0, 15, 61), color=P.SERIES[0])
    ax[1].set_xlabel("미래 5 s 동안 보행자와의 최소 거리 (m)")
    ax[1].set_ylabel("window 수")
    ax[1].set_title("실행 가능 window (10 m 안 보행자가 있는 것)", fontsize=11, loc="left")
    for a in ax:
        P.style_axes(a)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_maps(maps, spec, fps, path) -> None:
    fig, axes = plt.subplots(1, len(maps), figsize=(7 * len(maps), 7))
    for ax, (v, (gm, samples, s, ref, m_cut)) in zip(np.atleast_1d(axes), maps.items()):
        img = np.asarray(Image.open(ref))
        h, w = img.shape[:2]
        ax.imshow(img, extent=(0, w * s, -h * s, 0))
        ax.imshow(np.ma.masked_equal(gm.grid, 1), extent=(gm.x0, gm.x0 + gm.grid.shape[1] * gm.res, gm.y0,
                                                            gm.y0 + gm.grid.shape[0] * gm.res),
                  origin="lower", cmap="Greys", alpha=0.45, vmin=0, vmax=1)
        for smp in samples:
            if smp.track.label == 1:
                late = smp.m >= m_cut
                ax.plot(smp.xy[late, 0], smp.xy[late, 1], color=P.SERIES[1], lw=0.5)
        ax.set_title(f"{v}: 회색 = 불가능(앞 50% 궤적으로 만든 지도), 주황 = 뒤 50% 자전거", fontsize=10, loc="left")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
