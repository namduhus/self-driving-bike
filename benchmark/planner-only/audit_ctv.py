"""Compare CTV candidates and recorded cyclist at the same moving pedestrian."""
import argparse
import csv
import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import torch
import yaml

from bicycle_il.planner.load import load_planner

from evaluate import pedestrian_gap

ROOT = Path(__file__).resolve().parent
DT = 0.25


def passage(path, pedestrian, valid):
    """First forward crossing of the pedestrian's moving x, in the initial ego frame."""
    delta = path - pedestrian
    crosses = valid[:-1] & valid[1:] & (delta[:-1, 0] < 0) & (delta[1:, 0] >= 0)
    for k in np.flatnonzero(crosses):
        weight = -delta[k, 0] / (delta[k + 1, 0] - delta[k, 0])
        lateral = delta[k, 1] + weight * (delta[k + 1, 1] - delta[k, 1])
        speed = np.linalg.norm(path[k + 1] - path[k]) / DT
        return dict(time_s=float((k + weight)*DT), lateral_m=float(lateral), speed_m_s=float(speed))
    return dict(time_s=None, lateral_m=None, speed_m_s=None)


def write_csv(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, candidates):
    by_window = {}
    for candidate in candidates:
        by_window.setdefault(candidate["window"], []).append(candidate)
    summary = {}
    for cohort in ("target", "comparison"):
        group = [r for r in rows if r["cohort"] == cohort]
        differences = {"time_s": [], "speed_m_s": [], "lateral_m": []}
        longitudinal = 0
        for r in group:
            clear = [c for c in by_window[r["window"]] if c["gap_m"] >= 1]
            best = min(clear, key=lambda c:c["ade_m"])
            longitudinal += int(best["mean_abs_forward_error_m"] > best["mean_abs_lateral_error_m"])
            same = [c for c in clear if c["side"] == "same"]
            if same:
                best_same = min(same, key=lambda c:c["ade_m"])
                for k in differences:
                    differences[k].append(abs(best_same[k] - r["human_"+k]))
        summary[cohort] = dict(
            windows=len(group), clips=len({r["clip"] for r in group}),
            tracks=len({(r["clip"], r["track"]) for r in group}),
            overlap_groups=len({r["overlap_group"] for r in group}),
            recorded_crossed=sum(r["human_time_s"] is not None for r in group),
            any_same_clear=sum(r["same_clear"] > 0 for r in group),
            opposite_only_observed=sum(r["same_clear"] == 0 and r["opposite_clear"] > 0 for r in group),
            no_comparable_clear=sum(r["same_clear"] == 0 and r["opposite_clear"] == 0 for r in group),
            best_clear_forward_error_larger=longitudinal,
            best_same_clear_median_abs_difference={k:float(np.median(v)) if v else None for k,v in differences.items()})
    return summary


def plot_window(ax, paths, truth, ped, valid, row):
    for path in paths:
        ax.plot(*path.T, color="#E69F00", alpha=0.4, lw=0.8)
    ax.plot(*truth.T, color="#0072B2", lw=1.8)
    ax.plot(*np.where(valid[:, None], ped, np.nan).T, color="#009E73", ls="--", marker=".", ms=3)
    ax.scatter(0, 0, color="black", s=10)
    ax.set(aspect="equal", title=f"Clip {row['clip']}   Track {row['track']}   Window {row['window']}",
           xlabel="Forward (m)", ylabel="Left (m)")
    ax.grid(alpha=0.18)


@torch.inference_mode()
def replay(ids, meta, directory, cfg):
    planner = load_planner(cfg)
    models = Path(cfg["run"]) / "models"
    for name, expected in meta["sha256"].items():
        path = (models if name in ("sim_map_s2.pt", "sim_norm.npz") else directory) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Replay input changed: {name}")
    if planner.dt != DT or planner.n_samples != meta["samples"] or planner.steps != meta["steps"]:
        raise ValueError("Replay sampling configuration differs")
    with np.load(directory / "windows.npz") as windows, np.load(directory / "map_crops.npz") as maps:
        valid_ids = np.flatnonzero(maps["valid"])
        d = {k: windows[k][ids] for k in ("past", "ego_state", "goal", "future", "nb_past",
              "nb_past_valid", "nb_future", "nb_future_valid", "nb_mask", "nb_class")}
        crops = maps["crops"][ids]
    generated = []
    rng = torch.Generator().manual_seed(meta["seed"])
    # Draw the whole original batch before selecting the audit rows, preserving its RNG sequence.
    for offset in range(0, len(valid_ids), meta["batch_size"]):
        batch = valid_ids[offset:offset + meta["batch_size"]]
        noise = torch.randn((len(batch)*planner.n_samples, planner.latent_dim), generator=rng)
        keep = np.isin(batch, ids)
        if keep.any():
            take = np.searchsorted(ids, batch[keep])
            cond = planner.condition({k:v[take] for k,v in d.items()} | {"map":crops[take]})
            selected = noise.reshape(len(batch), planner.n_samples, -1)[keep].flatten(0, 1)
            paths = planner.decode(cond.repeat_interleave(planner.n_samples, dim=0), selected)
            generated.append(paths.reshape(len(take), planner.n_samples, -1, 2))
    return d, np.concatenate(generated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "ctv" / "avoidance-audit")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    original = ROOT / "ctv"
    meta = json.loads((original / "metrics.json").read_text())
    with (original / "windows.csv").open() as stream:
        source = {int(r["window"]): r for r in csv.DictReader(stream)}
    ids = np.array(sorted(i for i,r in source.items() if r["avoidance"] == "1" and r["has_ped_future"] == "1"))
    cfg = yaml.safe_load(Path("configs/planner.yaml").read_text())
    run = yaml.safe_load(Path("configs/planner-evaluation.yaml").read_text())
    directory = Path(yaml.safe_load(Path(run["ctv_config"]).read_text())["output_dir"])
    data, generated = replay(ids, meta, directory, cfg)
    actual = data["future"]
    people = data["nb_future"]
    valid = (data["nb_mask"] & (data["nb_class"] == 0))[:, :, None] & data["nb_future_valid"]
    ade = np.linalg.norm(generated - actual[:, None], axis=-1).mean(axis=-1)
    gaps = pedestrian_gap(generated, people, valid)
    actual_gap = pedestrian_gap(actual[:, None], people, valid)[:, 0]
    output, candidate_rows, figures = [], [], []
    for i, wid in enumerate(ids):
        r = source[wid]
        clear = gaps[i] >= 1
        fit = ade[i] <= 1
        for key, measurement in (("min_ade20", ade[i].min()), ("mean_ade", ade[i].mean()),
                                 ("clearance_share", clear.mean()), ("ade_le_1m_share", fit.mean())):
            np.testing.assert_allclose(measurement, float(r[key]), atol=1e-4, rtol=0)
        for key, flag in (("any_fit_and_clear", (clear & fit).any()), ("human_clearance", actual_gap[i] >= 1)):
            if flag != (r[key] == "True"):
                raise ValueError(f"Replay differs for window {wid}, {key}")
        if actual_gap[i] < 1 or not clear.any():
            continue
        cohort = "comparison" if (clear & fit).any() else "target"
        if cohort == "target" and fit.any():
            continue
        pos = data["nb_past"][i, :, -1]
        dist = np.linalg.norm(pos, axis=1)
        cone = (data["nb_mask"][i] & (data["nb_class"][i] == 0) & (dist <= 6)
                & (pos[:, 0] > 0) & (np.abs(np.degrees(np.arctan2(pos[:, 1],pos[:, 0]))) <= 15))
        who = np.where(cone, dist, np.inf).argmin()
        if not cone[who]:
            raise ValueError(f"No forward pedestrian at {wid}")
        ped = np.vstack([pos[who], people[i, who, :12]])
        seen = np.r_[True, valid[i, who, :12]]
        truth = np.vstack([[0., 0.], actual[i]])
        paths = np.concatenate([np.zeros((len(clear), 1, 2)), generated[i]], axis=1)
        human = passage(truth[:13], ped, seen)
        row = {k:int(r[k]) for k in ("window", "clip", "track", "tick")}
        row.update(cohort=cohort, pedestrian_slot=int(who), human_gap_m=actual_gap[i],
                   **{"human_"+k:v for k,v in human.items()})
        statuses = []
        for j, path in enumerate(paths):
            event = passage(path[:13], ped, seen)
            side = "unobserved"
            if human["lateral_m"] is not None and event["lateral_m"] is not None:
                side = "same" if np.sign(human["lateral_m"]) == np.sign(event["lateral_m"]) else "opposite"
            statuses.append(side)
            forward_err, lateral_err = np.abs(generated[i,j] - actual[i]).mean(axis=0)
            candidate_rows.append(dict(window=wid, candidate=j, ade_m=ade[i,j], gap_m=gaps[i,j],
                                       mean_abs_forward_error_m=forward_err, mean_abs_lateral_error_m=lateral_err,
                                       side=side, **event))
        eligible = np.asarray(statuses)[clear]
        row.update(clear_candidates=int(clear.sum()), same_clear=int(sum(eligible == "same")),
                   opposite_clear=int(sum(eligible == "opposite")), unobserved_clear=int(sum(eligible == "unobserved")))
        output.append(row)
        if cohort == "target":
            figures.append((paths, truth, ped, seen, row))

    # Group intersecting future sample intervals separately in each cohort.
    last = {}
    for r in sorted(output, key=lambda v:(v["cohort"], v["clip"], v["track"], v["tick"])):
        key = (r["cohort"], r["clip"], r["track"])
        previous, group = last.get(key, (-100, 0))
        if r["tick"] - previous >= actual.shape[1]:
            group += 1
        r["overlap_group"] = f"{r['clip']}-{r['track']}-{group}"
        last[key] = r["tick"], group
    write_csv(args.out / "windows.csv", output)
    write_csv(args.out / "candidates.csv", candidate_rows)
    summary = summarize(output, candidate_rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with PdfPages(args.out / "trajectories.pdf") as pdf:
        for start in range(0, len(figures), 6):
            fig, axes = plt.subplots(3, 2, figsize=(10, 10), layout="constrained")
            for ax, item in zip(axes.flat, figures[start:start+6]):
                plot_window(ax, *item)
            for ax in list(axes.flat)[len(figures[start:start+6]):]:
                ax.set_visible(False)
            handles = [Line2D([], [], color=c, ls=s, label=t) for c,s,t in
                       [("#E69F00","-","20 model paths (5 s)"),("#0072B2","-","Recorded cyclist (5 s)"),
                        ("#009E73","--","Target pedestrian (first 3 s)")]]
            fig.legend(handles=handles, loc="outside upper center", ncols=3)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
