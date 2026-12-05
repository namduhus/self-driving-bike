"""그래프 공통 스타일 (dataviz 기본 팔레트, light).

categorical 색은 고정 순서로만 배정한다. 앞 3색은 모든 쌍에서 색각 이상 구분 기준을 통과한다.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
BAND = "#ecebe7"  # 강조 구간 배경 (예: 자기안정 구간)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # blue, orange, aqua, yellow


def setup() -> None:
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"  # 로그 눈금의 수식 글꼴


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.xaxis.label.set_color(TEXT_PRIMARY)
    ax.yaxis.label.set_color(TEXT_PRIMARY)
