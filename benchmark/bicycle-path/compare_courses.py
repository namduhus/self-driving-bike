"""Summarize paired Figure 5 runs from their 50 Hz rear-wheel trajectories."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .course import build_course


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Parent of the student and teacher speed folders.")
    root = parser.parse_args().runs
    course = build_course(preview_m=0)
    speeds = (2.0, 3.0, 4.0, 4.5)
    episodes, segments = [], []
    fig, axes = plt.subplots(4, 1, sharex=True, sharey=True, figsize=(10, 7), layout="constrained")
    short = course.sections.index("short_back")
    for speed, ax in zip(speeds, axes):
        shade = ax.axvspan(*course.boundaries[short:short+2], color="0.85", label="Short lane return")
        for role, color, style in (("student", "#D55E00", "-"), ("teacher", "#0072B2", "--")):
            run = root / role / str(speed)
            meta = json.loads((run / "summary.json").read_text())
            data = np.genfromtxt(run / "trajectory.csv", names=True, delimiter=",")
            if (meta["episode"], meta["controller"], meta["initial_speed_and_cap_m_s"]) != ("figure5", role, speed):
                raise ValueError(f"Unexpected episode in {run}")
            s = data["progress_m"]
            error = np.abs(data["lateral_error_m"])
            completed = meta["termination"] == "path_end"
            fallen = bool(np.any(np.abs(data["roll_rad"]) > meta["fall_threshold_rad"]))
            if completed != (s[-1] >= course.lap_length) or fallen != meta["roll_threshold_exceeded"]:
                raise ValueError(f"Termination mismatch in {run}")
            np.testing.assert_allclose(
                [error.mean(), error.max(), data["speed_m_s"].mean(), data["t_s"][-1], s[-1], course.lap_length],
                [meta[k] for k in ("mean_abs_lateral_error_m", "max_abs_lateral_error_m", "mean_measured_speed_m_s",
                                    "simulation_s", "progress_m", "lap_length_m")], rtol=1e-9)
            np.testing.assert_allclose(np.diff(data["t_s"]), meta["step_s"], atol=1e-10)
            section_ids = np.searchsorted(course.boundaries[1:-1], s, side="right")
            peak = error.argmax()
            key = dict(speed_cap_m_s=speed, controller=role)
            episodes.append(dict(**key, completed=int(completed), fall=int(fallen), termination=meta["termination"],
                                 failure_reason=meta["fail_reason"], mean_speed_m_s=data["speed_m_s"].mean(),
                                 seconds=data["t_s"][-1], progress_m=s[-1], samples=len(s),
                                 mean_error_cm=100*error.mean(), max_error_cm=100*error[peak],
                                 peak_section=course.sections[section_ids[peak]], peak_progress_m=s[peak]))
            for i, name in enumerate(course.sections):
                e = error[section_ids == i]
                segments.append(dict(**key, section=name, samples=len(e),
                                     mean_error_cm=100*e.mean() if len(e) else None,
                                     max_error_cm=100*e.max() if len(e) else None))
            ax.plot(s, error*100, style, color=color, lw=1, label=role.capitalize())
        ax.set_title(f"{speed:.1f} m/s", loc="left", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + [shade], labels[1:] + [labels[0]], loc="outside upper center", ncols=3)
    fig.supylabel("Absolute rear-wheel lateral error (cm)")
    axes[-1].set_xlabel("Distance along the course (m)")
    axes[-1].set_xlim(0, course.lap_length)
    fig.savefig(root / "tracking.png", dpi=240)
    plt.close(fig)
    write_rows(root / "episodes.csv", episodes)
    write_rows(root / "sections.csv", segments)


if __name__ == "__main__":
    main()
