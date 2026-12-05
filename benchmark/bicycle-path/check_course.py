"""Check Figure 5 landmarks, lap progress and wrapped preview; save the course map."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from bicycle_il.rl.path import points_at, project
from .course import build_course


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    course = build_course(12.)
    path = course.path
    length = course.lap_length
    n = round(length/path.ds)
    checkpoints = points_at(path, torch.tensor(course.boundaries)[None])[0].numpy()
    # Read pixel centres in the published 1243 x 446 Fig. 5 PNG. Coordinates are
    # diagnostic measurements of the schematic (slalom joins are unmarked).
    landmarks = {
        0:(601,310), 1:(637,310), 2:(637,310), 3:(670,310), 7:(1073,444),
        8:(1079,110), 9:(1039,110), 10:(905,150), 11:(872,150),
        12:(738,110), 13:(704,110), 14:(671,90), 15:(638,90), 16:(605,110),
        17:(571,110), 18:(565,310), 19:(601,310),
    }
    # The two dimensioned 20 m transfers each span 134 px.
    px_per_m = 134/20
    differences = {}
    for i, pixel in landmarks.items():
        measured = (np.array(pixel) - landmarks[0]) * [1, -1] / px_per_m
        name = course.sections[i-1] if i else "origin"
        differences[name] = float(np.linalg.norm(checkpoints[i] - measured))
    np.testing.assert_allclose(checkpoints[[0, -1]], [[0,0], [0,0]], atol=1e-9)
    np.testing.assert_allclose(checkpoints[[1,2]], [[5,0], [5,0]], atol=0.001)
    np.testing.assert_allclose(checkpoints[[7,8,10,14]], [[70,-20],[70,30],[45,24],[10,33]], atol=0.001)
    np.testing.assert_allclose(path.xy[0,n:], path.xy[0,:path.num_points-n], atol=1e-10)

    # Replay an ideal rear contact point with the same local projection as MuJoCo.
    # Include both visits to the circle tangent and both sides of the finish.
    idx = torch.zeros(1, dtype=torch.long)
    progress = []
    for i in range(n+2):
        pr = project(path, path.xy[:,i], path.psi[:,i], idx)
        idx = pr["idx"]
        progress.append(float(pr["s"][0]))
    np.testing.assert_allclose(progress, np.arange(n+2)*path.ds, atol=1e-9, rtol=0)
    first_finish = int(np.flatnonzero(np.asarray(progress) >= length)[0])
    assert first_finish in (n,n+1) and progress[n-1] < length
    # Stop at the start or hold at the circle entrance instead of following it.
    for s in (0., 5.):
        idx = torch.tensor([round(s/path.ds)])
        point = torch.tensor([[s, 0.]], dtype=torch.float64)
        for _ in range(100):
            pr = project(path, point, path.psi[:,0], idx)
            idx = pr["idx"]
        assert abs(float(pr["s"][0]) - s) < 0.001

    fig, ax = plt.subplots(figsize=(10,5.4), layout="constrained")
    xy = path.xy[0,:n+1].numpy()
    ax.plot(*xy.T, color="#0072B2", lw=2)
    for i in (1,5,7,9,13,17):
        j = round((course.boundaries[i]+course.boundaries[i+1])/2/path.ds)
        ax.annotate("", xy[j+7], xy[j-7], arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=2))
    ax.scatter(0,0,color="#D55E00",s=35,zorder=3)
    ax.annotate("Start / finish", (0,0), (-12,-8), textcoords="data")
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal", title="Reconstructed bicycle benchmark course")
    ax.grid(alpha=0.2)
    fig.savefig(out/"course.png", dpi=180)
    plt.close(fig)
    report = dict(lap_length_m=length, sample_spacing_m=path.ds, lap_intervals=n,
                  finish_first_reached_at_m=progress[first_finish],
                  checked_positions=n+2, held_start_and_circle_entry_steps_each=100,
                  schematic_landmark_errors_m=differences,
                  section_end_m=dict(zip(course.sections, course.boundaries[1:])))
    (out/"geometry.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
