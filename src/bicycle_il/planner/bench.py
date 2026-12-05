"""4b 경로 판단 비교의 공통 준비: 데이터 읽기, 장면 분할, 정규화, 평가 묶음, 경로 지표. 모든 4b 모델이 같은 것을 쓴다.

평가 묶음: SDD test 장면(전체·상호작용·회피), CTV(학습에 안 쓴 데이터: 전체·자전거-보행자 P2·회피).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from bicycle_il.planner.baselines import GMMPlanner, MSEPlanner, ade, collides, min_ade
from bicycle_il.planner.codecs import make_codec
from bicycle_il.planner.evaluate import avoidance_mask, off_map_fraction, path_feasible
from bicycle_il.planner.fit import split_by_scene, window_features
from bicycle_il.planner.flow import FlowPlanner, medoid


def blur_goal(goal: np.ndarray, mode: str, noise_m: float, seed: int) -> np.ndarray:
    """목표점 (n, 2) [m] ego frame → 입력으로 줄 목표점.

    full: 그대로 / none: 0 (목표 없음) / noisy: 등방 정규 잡음 σ = noise_m를 더함(window마다 고정, 주인 위치를 부정확하게
    아는 경우) / direction: 방향 단위 벡터만(거리 정보 없음).
    """
    if mode == "full":
        return goal
    if mode == "none":
        return np.zeros_like(goal)
    if mode == "noisy":
        return (goal + noise_m * np.random.default_rng(seed).standard_normal(goal.shape)).astype(goal.dtype)
    if mode == "direction":
        return (goal / np.maximum(np.linalg.norm(goal, axis=-1, keepdims=True), 1e-6)).astype(goal.dtype)
    raise ValueError(mode)


def load_windows(window_dir: Path) -> dict:
    """windows.npz + map_crops.npz → 실행 가능하고 지도 조각이 있는 window만 (d["map"] (n, H, W) uint8 포함)."""
    d = dict(np.load(window_dir / "windows.npz"))
    c = dict(np.load(window_dir / "map_crops.npz"))
    keep = d["feasible"] & c["valid"]
    d = {k: v[keep] for k, v in d.items()}
    d["map"] = c["crops"][keep]
    return d


@dataclass
class Bench:
    sdd: dict
    ctv: dict
    test_scene: str
    scene_fraction: dict
    is_tr: np.ndarray
    is_va: np.ndarray
    is_te: np.ndarray
    X: torch.Tensor  # (n_sdd, D) 정규화한 특징 (SDD train 통계)
    Y: torch.Tensor  # (n_sdd, K, 2)
    M: torch.Tensor  # (n_sdd, 1, H, W) uint8
    Xc: torch.Tensor  # CTV 특징 (같은 정규화)
    Mc: torch.Tensor
    groups: dict  # {"sdd_test": (window dict, {이름: mask}), "ctv": (...)}
    crop: dict
    feas: dict
    x_mean: np.ndarray | None = None  # 특징 정규화 (SDD train 통계). 증강 데이터에도 같은 값을 쓴다
    x_std: np.ndarray | None = None

    def features(self, d: dict) -> torch.Tensor:
        """window dict → 같은 정규화를 한 특징 (n, D)."""
        return torch.from_numpy((window_features(d) - self.x_mean) / self.x_std)

    def sel(self, t: torch.Tensor, mask: np.ndarray) -> torch.Tensor:
        return t[torch.from_numpy(np.flatnonzero(mask))]


def prepare(cfg: dict) -> Bench:
    """cfg: configs/stage4b/{baselines, flow}.yaml (sdd_config, ctv_config, avoidance, split)."""
    sdd_cfg, ctv_cfg, av = (yaml.safe_load(open(cfg[k])) for k in ("sdd_config", "ctv_config", "avoidance"))
    sdd = load_windows(Path(sdd_cfg["windows"]["output_dir"]))
    ctv = load_windows(Path(ctv_cfg["output_dir"]))
    for i, d in enumerate((sdd, ctv)):  # 목표점을 흐리게 주는 실험 (입력만 바꾸고 정답·평가는 그대로)
        d["goal_true"] = d["goal"].copy()
        d["goal"] = blur_goal(d["goal"], cfg.get("goal_mode", "full"), cfg.get("goal_noise_m", 3.0), seed=100 + i)
    meta = json.loads((Path(sdd_cfg["windows"]["output_dir"]) / "meta.json").read_text())
    scene = np.array([v.split("/")[0] for v in np.array(meta["videos"])[sdd["video"]]])
    test_scene, frac, is_tr, is_va, is_te, _ = split_by_scene(scene, sdd["video"], cfg["split"]["test_fraction_target"],
                                                              cfg["split"]["val_video_fraction"])
    x_all = window_features(sdd)
    mu, sd = x_all[is_tr].mean(0), x_all[is_tr].std(0) + 1e-3
    norm = lambda d: torch.from_numpy((window_features(d) - mu) / sd)  # noqa: E731
    rule = av["rule"]
    kw = dict(radius=rule["pedestrian_radius_m"], half_angle_deg=rule["pedestrian_half_angle_deg"],
              min_lateral=rule["min_lateral_deviation_m"])
    te = {k: v[is_te] for k, v in sdd.items()}
    groups = {"sdd_test": (te, {"all": np.ones(int(is_te.sum()), bool), "interaction": te["interaction"],
                                "avoid": avoidance_mask(te, **kw)}),
              "ctv": (ctv, {"all": np.ones(len(ctv["future"]), bool), "p2": np.char.startswith(ctv["scenario"], "P2"),
                            "avoid": avoidance_mask(ctv, **kw)})}
    return Bench(sdd, ctv, test_scene, frac, is_tr, is_va, is_te, norm(sdd), torch.from_numpy(sdd["future"]),
                 torch.from_numpy(sdd["map"][:, None]), norm(ctv), torch.from_numpy(ctv["map"][:, None]), groups,
                 sdd_cfg["map"]["crop"], sdd_cfg["feasibility"], mu, sd)


def path_metrics(pred: np.ndarray, d: dict, mask: np.ndarray, crop: dict, feas: dict, dt: float, r_col: float) -> dict:
    """예측 경로 (B, K, 2)의 지표 (mask 안 평균): ADE, FDE, 지도 밖 점 비율, 실행 가능 비율, 보행자 충돌 비율."""
    y, p = d["future"][mask], pred[mask]
    peds = d["nb_mask"][mask] & (d["nb_class"][mask] == 0)
    valid = d["nb_future_valid"][mask] & peds[..., None]
    col = collides(torch.from_numpy(np.ascontiguousarray(p)), torch.from_numpy(d["nb_future"][mask]), torch.from_numpy(valid), r_col)
    return {"ade": float(np.linalg.norm(p - y, axis=-1).mean()), "fde": float(np.linalg.norm(p[:, -1] - y[:, -1], axis=-1).mean()),
            "off_map": float(off_map_fraction(p, d["map"][mask], crop["front_m"], crop["back_m"], crop["side_m"]).mean()),
            "feasible": float(path_feasible(p, d["ego_state"][mask, 0], dt, feas["v_min_m_s"], feas["kappa_max_per_m"],
                                            feas["phi_max_deg"]).mean()),
            "collision": float(col.float().mean())}


def build_planner(kind: str, mc: dict, d_in: int, y_tr: torch.Tensor, feas: dict, dt: float = 0.25):
    """kind "mse" | "gmm" | "flow", mc: 모델 설정, y_tr (n, K, 2): 학습 정답 (GMM 모드 초기값·flow 정규화 통계에 씀).

    mc["use_map"]이 참이면 ego 지도 조각 (B, 1, H, W)을 MapCNN(mc["d_map"], 기본 128)으로 줄여 조건에 이어 붙인다.
    지도 입력 모델은 loss·sample·forward에 지도를 함께 넘겨야 한다 (val_metric, predict_paths의 m).
    """
    mp = dict(use_map=bool(mc.get("use_map", False)), d_map=int(mc.get("d_map", 128)))
    if kind == "mse":
        return MSEPlanner(d_in, mc["hidden"], y_tr.shape[1], **mp)
    if kind == "gmm":
        return GMMPlanner(d_in, mc["hidden"], y_tr.shape[1], mc["modes"], init_path=y_tr.mean(0), **mp)
    codec = make_codec(mc["codec"], y_tr.shape[1], dt, mc.get("dct_n", 6), feas)
    z = codec.encode(y_tr)
    return FlowPlanner(d_in, mc["hidden"], y_tr.shape[1], z.mean(0), z.std(0), cond_dim=mc["cond_dim"], t_dim=mc["t_dim"],
                       codec=codec, net=mc["net"], conv_channels=mc["conv_channels"], conv_blocks=mc["conv_blocks"], **mp)


def val_metric(kind: str):
    """조기 종료 기준: MSE = ADE, GMM = minADE (모드 전부), flow = 잡음·τ를 고정한 flow matching loss.
    지도 입력 모델이면 fit이 넷째 인자로 지도를 넘긴다."""
    return {"mse": lambda m, a, y, mp=None: ade(m(a, mp), y).mean(), "gmm": lambda m, a, y, mp=None: min_ade(m(a, mp)[1], y)[0].mean(),
            "flow": lambda m, a, y, mp=None: m.loss(a, y, mp, generator=torch.Generator().manual_seed(123))}[kind]


@torch.no_grad()
def predict_paths(kind: str, model, x: torch.Tensor, device: str, n_samples: int = 20, steps: int = 10,
                  seed: int = 0, m: torch.Tensor | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """→ 대표 경로 (B, K, 2), 여러 경로 (B, S, K, 2), 여러 경로의 가중치 (B, S) (합 1).

    대표 경로: MSE 예측 / GMM 최빈 모드 / flow 표본 n_samples개의 medoid. 여러 경로: MSE 1개 / GMM 모드(가중치 π) / flow 표본(균등).
    m: 지도 입력 모델의 ego 지도 조각 (B, 1, H, W) {0, 1} (uint8 가능). 지도 없는 모델은 None.
    """
    model.eval()
    x = x.to(device)
    m = None if m is None else m.to(device)
    if kind == "mse":
        rep = model(x, m).cpu()
        return rep.numpy(), rep[:, None].numpy(), np.ones((len(rep), 1), np.float32)
    if kind == "gmm":
        log_pi, modes, _ = model(x, m)
        modes, pi = modes.cpu(), log_pi.softmax(-1).cpu()
        return modes[torch.arange(len(modes)), pi.argmax(-1)].numpy(), modes.numpy(), pi.numpy()
    s = model.sample(x, m, n_samples=n_samples, steps=steps, generator=torch.Generator().manual_seed(seed + 1000)).cpu()
    return medoid(s).numpy(), s.numpy(), np.full(s.shape[:2], 1.0 / s.shape[1], np.float32)
