"""Reconstruct Weyrer et al. Fig. 5 in the rear contact point's initial frame."""
import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid

from bicycle_il.rl.path import Paths


@dataclass(frozen=True)
class Course:
    path: Paths
    lap_length: float
    sections: tuple
    boundaries: np.ndarray


# (name, primitive, length or radius [m], lateral offset [m] or signed turn [deg]).
# Lane offsets are in each segment's incoming frame (+left).
SECTIONS = (
    ("start", "line", 5, 0),
    ("circle", "arc", 10, 360),
    ("circle_exit", "line", 5, 0),
    ("slalom_entry", "arc", 10, -90),
    ("slalom_left", "arc", 10, 180),
    ("slalom_right", "arc", 10, -180),
    ("slalom_exit", "arc", 10, 90),
    ("wide_turn", "arc", 25, 180),
    ("approach_long", "line", 5, 0),
    ("long_out", "lane", 20, 6),
    ("long_middle", "line", 5, 0),
    ("long_back", "lane", 20, -6),
    ("approach_short", "line", 5, 0),
    ("short_out", "lane", 5, -3),
    ("short_middle", "line", 5, 0),
    ("short_back", "lane", 5, 3),
    ("approach_return", "line", 5, 0),
    ("return_turn", "arc", 15, 180),
    ("finish", "line", 5, 0),
)


def primitive(kind, size, offset):
    """Dense local samples including both ends; return arc length, x, y, heading, curvature."""
    if kind == "arc":
        turn = math.radians(offset)
        s = np.linspace(0., abs(turn)*size, math.ceil(abs(turn)*size/0.01)+1)
        k = np.sign(turn)/size
        angle = s*k
        return s, np.sin(angle)/k, (1-np.cos(angle))/k, angle, np.full_like(s,k)
    if kind == "line":
        s = np.array([0., float(size)])
        zeros = np.zeros_like(s)
        return s, s, zeros, zeros, zeros
    u = np.linspace(0., 1., math.ceil(size/0.002)+1)
    x = size*u
    y = offset*u**3*(10 - 15*u + 6*u**2)
    slope = offset/size * 30*u**2*(1-u)**2
    d2 = offset/size**2 * 60*u*(1-u)*(1-2*u)
    s = cumulative_trapezoid(np.hypot(1.,slope), x, initial=0.)
    return s, x, y, np.arctan(slope), d2/(1+slope**2)**1.5


def build_course(preview_m, spacing=0.1):
    if not (preview_m >= 0 and spacing > 0):
        raise ValueError("Invalid preview or spacing")
    origin = np.zeros(2)
    heading = 0.
    bounds = [0.]
    pieces = []
    for _, kind, size, offset in SECTIONS:
        s, x, y, angle, curvature = primitive(kind, size, offset)
        c, sn = math.cos(heading), math.sin(heading)
        xx = origin[0] + c*x - sn*y
        yy = origin[1] + sn*x + c*y
        pieces.append((s, xx, yy, angle + heading, curvature))
        bounds.append(bounds[-1]+s[-1])
        origin = np.array([xx[-1], yy[-1]])
        heading += angle[-1]
    if np.linalg.norm(origin) > 1e-8 or abs(math.remainder(heading, 2*math.pi)) > 1e-8:
        raise ValueError("Course does not close at the starting pose")
    length = bounds[-1]
    # One lap ends on a grid point. Wrap the next lap for policy waypoints past the finish.
    n = math.ceil(length/spacing)
    ds = length/n
    grid = np.arange(n + math.ceil(preview_m/ds) + 2)
    s = (grid % n)*ds
    section = np.searchsorted(bounds[1:], s, side="right")
    values = np.empty((4, len(s)))
    for i, (local, *columns) in enumerate(pieces):
        mask = section == i
        for out, column in zip(values, columns):
            out[mask] = np.interp(s[mask]-bounds[i], local, column)
    values[2] += (grid // n)*heading
    x, y, angle, curvature = torch.from_numpy(values)
    path = Paths(torch.stack((x,y), dim=-1)[None], angle[None], curvature[None], ds)
    return Course(path, float(length), tuple(v[0] for v in SECTIONS), np.array(bounds))
