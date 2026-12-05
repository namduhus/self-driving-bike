"""데모용 겉모양 형상 (공유 전기자전거 스타일). 물리에는 영향이 없다: 충돌 없음(contype 0), 질량 없음(inertial을 직접 줌).

모양 치수는 configs/stage1/visual_*.yaml에 두고, 점의 위치는 자전거 기하(w, c, λ, rR, rF)로 계산한다.
그래서 같은 스타일이 휠베이스·조향축이 다른 자전거(A형, B형)에 맞게 놓인다.

좌표 (입력 치수): 기준 자세(직립, 조향 0)의 월드 z-up. x 전방(뒷바퀴 접지점 기준), z 지면 위 높이, y 왼쪽.
조향축 위 높이 h의 점: A(h) = (w + c − h·tan λ, 0, h).
출력은 강체별 geom XML 문자열 목록이며 각 강체 원점 기준이다.
    rear_frame  원점 = 뒷바퀴 중심     front_frame  원점 = 조향축 위 앞바퀴 높이의 점(asset.steer_point)
    rear_wheel  원점 = 뒷바퀴 중심     front_wheel  원점 = 앞바퀴 중심 (바퀴 형상은 바퀴와 함께 돈다)
"""

from __future__ import annotations

import math

import numpy as np

VIS = 'contype="0" conaffinity="0" group="1"'


def _v(a) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(a))


def _rgba(c) -> str:
    c = list(c)
    return _v(c + [1.0] if len(c) == 3 else c)


def capsule(p0, p1, r, rgba) -> str:
    return f'<geom type="capsule" fromto="{_v(p0)} {_v(p1)}" size="{r:.6g}" rgba="{_rgba(rgba)}" {VIS}/>'


def box(center, half, rgba, pitch_deg: float = 0.0) -> str:
    """xz 평면에서 pitch_deg만큼 기운 상자 (y축 기준 회전, MuJoCo euler 도 단위)."""
    rot = f' euler="0 {pitch_deg:.6g} 0"' if abs(pitch_deg) > 1e-9 else ""
    return f'<geom type="box" pos="{_v(center)}" size="{_v(half)}"{rot} rgba="{_rgba(rgba)}" {VIS}/>'


def cylinder_y(center, r, half_width, rgba) -> str:
    """축이 y(바퀴 축)인 원기둥."""
    return f'<geom type="cylinder" pos="{_v(center)}" size="{r:.6g} {half_width:.6g}" euler="90 0 0" rgba="{_rgba(rgba)}" {VIS}/>'


def cylinder_fromto(p0, p1, r, rgba) -> str:
    """축이 p0 → p1인 원기둥."""
    return f'<geom type="cylinder" fromto="{_v(p0)} {_v(p1)}" size="{r:.6g}" rgba="{_rgba(rgba)}" {VIS}/>'


def load_style(path) -> dict:
    """스타일 YAML. base: <다른 스타일>이 있으면 그것을 먼저 읽고 이 파일의 값으로 덮어쓴다 (중첩 dict는 재귀)."""
    import yaml

    from bicycle_il.assets.bicycle import _spec_path

    with open(_spec_path(path)) as f:
        st = yaml.safe_load(f)
    if not st.get("base"):
        return st

    def merge(a: dict, b: dict) -> dict:
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        return out

    return merge(load_style(st["base"]), {k: v for k, v in st.items() if k != "base"})


def _bezier(p0, p1, p2, n):
    t = np.linspace(0, 1, n + 1)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def _arc(center, radius, a0_deg, a1_deg, n):
    """xz 평면 원호 위 점들. 각도 0 = 전방(+x), 90 = 위."""
    a = np.radians(np.linspace(a0_deg, a1_deg, n + 1))
    return np.stack([center[0] + radius * np.cos(a), np.full_like(a, center[1]), center[2] + radius * np.sin(a)], -1)


def _chain(points, r, rgba) -> list[str]:
    return [capsule(points[i], points[i + 1], r, rgba) for i in range(len(points) - 1)]


def wheel_geoms(r: float, st: dict, hub_r: float, hub_hw: float, rgba_tire, rgba_rim, rgba_hub) -> list[str]:
    """바퀴 원점 기준: 타이어 고리(capsule n개), 일체형 휠 바큇살, 림, 허브. y축 기준 회전 대칭."""
    t = st["tire"]
    tube = t["width_m"] / 2
    ring = _arc(np.zeros(3), r - tube, 0, 360, int(t["segments"]))
    out = _chain(ring, tube, rgba_tire)
    rim_r = r * t["rim_radius_frac"]
    out += _chain(_arc(np.zeros(3), rim_r, 0, 360, int(t["segments"])), t["rim_tube_m"], rgba_rim)
    for k in range(int(t["spokes"])):
        a = 2 * math.pi * k / int(t["spokes"])
        d = np.array([math.cos(a), 0.0, math.sin(a)])
        out.append(capsule(d * hub_r * 0.9, d * rim_r, t["spoke_radius_m"], rgba_rim))
    out.append(cylinder_y(np.zeros(3), hub_r, hub_hw, rgba_hub))
    return out


def styled_visuals(asset, style: dict, frame_rgba) -> dict[str, list[str]]:
    """→ {"rear_frame", "front_frame", "rear_wheel", "front_wheel": [geom XML, ...]} (각 강체 원점 기준)."""
    p = asset.params
    w, c, lam, rR, rF = p.w, p.c, p.lam, p.rR, p.rF
    col = {k: v for k, v in style["colors"].items()}
    frame = list(frame_rgba)
    dark, metal = col["dark"], col["metal"]
    A = lambda h: np.array([w + c - h * math.tan(lam), 0.0, h])  # noqa: E731  조향축 위 높이 h
    o_rear, o_steer = np.asarray(asset.rear_hub), np.asarray(asset.steer_point)
    hub_r = np.array([0.0, 0.0, rR])
    hub_f = np.array([w, 0.0, rF])
    f, fr = style["frame"], style["front"]
    rear: list[str] = []
    front: list[str] = []

    # ---- 뒷 차체: 헤드튜브, 낮게 굽은 다운튜브, 시트튜브·포스트·안장, 스테이, 배터리, 체인 덮개, 흙받이, 바구니
    ht0, ht1 = A(f["head_tube"]["bottom_m"]), A(f["head_tube"]["top_m"])
    bb = np.array([f["bottom_bracket"]["x_frac"] * w, 0.0, f["bottom_bracket"]["height_m"]])
    ctrl = np.array([ht0[0] - f["down_tube_bend"]["back_m"], 0.0, bb[2] + f["down_tube_bend"]["up_m"]])
    rear += [capsule(ht0, ht1, f["head_tube"]["radius_m"], frame)]
    rear += _chain(_bezier(ht0, ctrl, bb, 8), f["tube_radius_m"], frame)
    st_top = np.array([f["seat_tube_top"]["x_frac"] * w, 0.0, f["seat_tube_top"]["height_m"]])
    rear.append(capsule(bb, st_top, f["tube_radius_m"] * 0.8, frame))
    sd = f["saddle"]
    saddle = np.array([sd["x_frac"] * w, 0.0, sd["height_m"]])
    rear.append(capsule(st_top, saddle - [0, 0, sd["size_m"][2] / 2], f["seat_post_radius_m"], metal))  # 안장 아랫면까지
    rear.append(box(saddle, np.array(sd["size_m"]) / 2, col["saddle"]))
    for y in (-f["stay_half_gap_m"], f["stay_half_gap_m"]):
        rear.append(capsule(bb + [0, y, 0], hub_r + [0, y, 0], f["stay_radius_m"], frame))  # 체인스테이
        mid = bb + f["seat_stay_from_frac"] * (st_top - bb)
        rear.append(capsule(mid + [0, y, 0], hub_r + [0, y, 0], f["stay_radius_m"], frame))  # 시트스테이
    seat_dir = (st_top - bb) / np.linalg.norm(st_top - bb)
    back = np.array([-seat_dir[2], 0.0, seat_dir[0]])  # 시트튜브에 수직, 뒤쪽 (뒤로 기운 시트튜브면 뒤·약간 아래)
    bt = f["battery"]
    bc = bb + (st_top - bb) * np.mean(bt["along_seat_tube"]) + back * bt["offset_back_m"]
    pitch = math.degrees(math.atan2(seat_dir[0], seat_dir[2]))  # z축에서 x 쪽으로 기운 각
    length = np.linalg.norm(st_top - bb) * (bt["along_seat_tube"][1] - bt["along_seat_tube"][0])
    rear.append(box(bc, [bt["thickness_m"] / 2, bt["width_m"] / 2, length / 2], col["battery"], pitch))
    cg = f["chain_guard"]
    mid = (bb + hub_r) / 2 + [0, -cg["y_m"], 0]
    ang = math.degrees(math.atan2(-(bb[2] - hub_r[2]), bb[0] - hub_r[0]))
    rear.append(box(mid, [np.linalg.norm(bb - hub_r) / 2 + 0.05, cg["thickness_m"] / 2, cg["height_m"] / 2], dark, ang))
    fd = f["rear_fender"]
    arc = _arc(hub_r, rR + fd["gap_m"], fd["angles_deg"][0], fd["angles_deg"][1], 8)
    for y in np.linspace(-fd["width_m"] / 2, fd["width_m"] / 2, 2):
        rear += _chain(arc + [0, y, 0], fd["thickness_m"], dark)
    bk = f["basket"]
    bkc = A(bk["height_m"]) + [bk["x_ahead_m"], 0, 0]
    sx, sy, sz = np.array(bk["size_m"]) / 2
    tw = bk["wall_m"] / 2
    for cx, cy, hx, hy in ((sx, 0, tw, sy), (-sx, 0, tw, sy), (0, sy, sx, tw), (0, -sy, sx, tw)):
        rear.append(box(bkc + [cx, cy, 0], [hx, hy, sz], dark))
    rear.append(box(bkc - [0, 0, sz], [sx, sy, tw], dark))
    rear.append(capsule(A(bk["height_m"] - sz), bkc - [sx, 0, sz], f["stay_radius_m"], dark))  # 바구니 받침
    su = style.get("sensor_unit")  # 데모: 인지 장비 (카메라 + 소형 3D LiDAR) 상자를 바구니 앞에. 위치는 장비 설정과 같게
    if su:
        c0 = np.array([su["x_m"], 0.0, su["height_m"]])
        hb = np.array(su["box_m"]) / 2
        rear.append(box(c0, hb, col.get("sensor", dark)))
        ld = su["lidar"]
        z0 = c0[2] + hb[2]
        rear.append(cylinder_fromto(c0 + [0, 0, hb[2]], [c0[0], 0, z0 + ld["height_m"]], ld["radius_m"], col.get("lidar", metal)))
        rear.append(cylinder_fromto([c0[0], 0, z0 + ld["height_m"]], [c0[0], 0, z0 + ld["height_m"] + 0.008], ld["radius_m"] * 1.05,
                                    dark))  # 윗뚜껑
        cm = su["camera"]
        lens0 = c0 + [hb[0], 0, cm["z_offset_m"]]
        rear.append(cylinder_fromto(lens0, lens0 + [cm["length_m"], 0, 0], cm["radius_m"], col.get("lens", dark)))
        rear.append(capsule(bkc + [sx, 0, -sz / 2], c0 - [hb[0], 0, hb[2] / 2], f["stay_radius_m"], dark))  # 받침대

    # ---- 핸들·포크 (조향과 함께 돎): 포크 다리, 긴 핸들 기둥, 핸들바·손잡이, 단말, 앞 흙받이
    crown = A(fr["fork_crown_height_m"])
    for y in (-fr["fork_half_gap_m"], fr["fork_half_gap_m"]):
        front.append(capsule(crown + [0, y, 0], hub_f + [0, y, 0], fr["fork_radius_m"], frame))
    front.append(capsule(crown + [0, -fr["fork_half_gap_m"], 0], crown + [0, fr["fork_half_gap_m"], 0],
                         fr["fork_radius_m"], frame))
    col_top = A(fr["column_top_m"])
    front.append(capsule(A(f["head_tube"]["top_m"]), col_top, fr["column_radius_m"], dark))
    hb = fr["handlebar"]
    bar_c = col_top + [hb["forward_m"], 0, hb["rise_m"]]
    front.append(capsule(col_top, bar_c, fr["column_radius_m"] * 0.8, dark))
    front.append(capsule(bar_c + [0, -hb["half_width_m"], 0], bar_c + [0, hb["half_width_m"], 0], hb["radius_m"], metal))
    for s in (-1, 1):
        g0 = bar_c + [0, s * (hb["half_width_m"] - hb["grip_m"]), 0]
        front.append(capsule(g0, bar_c + [0, s * hb["half_width_m"], 0], hb["radius_m"] * 1.6, dark))
    front.append(box(col_top + [0, 0, 0.02], np.array(fr["display_size_m"]) / 2, col["display"]))
    ff = fr["front_fender"]
    farc = _arc(hub_f, rF + ff["gap_m"], ff["angles_deg"][0], ff["angles_deg"][1], 6)
    front += _chain(farc, ff["thickness_m"], dark)

    # ---- 강체 원점 기준으로 옮기기 (문자열의 fromto/pos 좌표를 직접 만들었으므로 여기서 다시 만든다)
    def shift(geoms: list[str], o: np.ndarray) -> list[str]:
        out = []
        for g in geoms:
            for key in ("fromto", "pos"):
                k0 = g.find(f'{key}="')
                if k0 < 0:
                    continue
                k1 = g.find('"', k0 + len(key) + 2)
                vals = np.array(g[k0 + len(key) + 2:k1].split(), dtype=float).reshape(-1, 3) - o
                g = g[:k0] + f'{key}="{_v(vals.ravel())}"' + g[k1 + 1:]
            out.append(g)
        return out

    hubs = style["hub"]
    return {
        "rear_frame": shift(rear, o_rear),
        "front_frame": shift(front, o_steer),
        "rear_wheel": wheel_geoms(rR, style, hubs["rear_radius_m"], hubs["rear_half_width_m"],
                                  col["tire"], col["rim"], col["hub_motor"]),
        "front_wheel": wheel_geoms(rF, style, hubs["front_radius_m"], hubs["front_half_width_m"],
                                   col["tire"], col["rim"], col["rim"]),
    }
