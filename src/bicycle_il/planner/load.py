"""경로 판단(π_high) 모델 불러오기: 4b flow planner 체크포인트 + 입력 정규화 → window에서 경로 (5단계 연결용).

설정 (configs/stage5/planner.yaml)
    run        학습 실행 폴더 (scripts/stage4b/sim_filter_train.py 출력). 그 안의 config.yaml(모델·데이터 설정),
               models/<train_set>_s<seed>.pt(가중치 + 출력 정규화 buffer), models/<train_set>_norm.npz(입력 특징 mean·std)
    train_set  학습 묶음 이름 (formula | sim), seed. 입력 정규화는 models/<train_set>_norm.npz
    variant    (선택) 모델 이름. 가중치는 models/<variant>_s<seed>.pt, 지도 사용 여부는 실행 config의 variants에서 찾는다.
               없으면 variant = train_set, 지도 없음 (지도 변형 이전 실행과 호환)
    select     대표 경로 고르기: densest (가장 붐비는 표본, k개 이웃) | medoid
    sampling   {n_samples, steps}
입력: window 배열 dict (bicycle_il.data.windows.stack 형식: past (B, T_p, 2), ego_state (B, 3), goal (B, 2), nb_* ...), ego frame.
      지도 입력 모델이면 windows["map"] (B, H, W) {0, 1} ego 지도 조각도 필요 (bicycle_il.data.maps.crop_ego, 4b와 같은 크기)
출력: 대표 경로 (B, K, 2) [m] ego frame, 0.25 s 간격 (window 표본 간격), 표본 (B, S, K, 2)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from bicycle_il.planner.bench import build_planner
from bicycle_il.planner.fit import window_features
from bicycle_il.planner.flow import densest, medoid


@dataclass
class Planner:
    model: torch.nn.Module
    mean: np.ndarray  # (D,) 입력 특징 정규화
    std: np.ndarray
    n_samples: int
    steps: int
    select: str
    densest_k: int
    dt: float  # waypoint 간격 [s]
    device: str = "cpu"
    use_map: bool = False  # True면 plan()에 windows["map"] (B, H, W)가 필요

    @torch.no_grad()
    def plan(self, windows: dict, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """→ (대표 경로 (B, K, 2), 표본 (B, S, K, 2)) [m] ego frame. 표본 잡음은 seed + 1000 generator (4b 평가와 같은 규약)."""
        x = torch.from_numpy(((window_features(windows) - self.mean) / self.std).astype(np.float32)).to(self.device)
        m = None
        if self.use_map:
            if "map" not in windows:
                raise KeyError("지도 입력 planner: windows['map'] (B, H, W) ego 지도 조각이 필요하다")
            m = torch.from_numpy(np.ascontiguousarray(windows["map"])[:, None]).to(self.device)
        s = self.model.sample(x, m, n_samples=self.n_samples, steps=self.steps,
                              generator=torch.Generator().manual_seed(seed + 1000)).cpu()
        rep = densest(s, self.densest_k) if self.select == "densest" else medoid(s)
        return rep.numpy(), s.numpy()

    @torch.no_grad()
    def condition(self, windows: dict) -> torch.Tensor:
        """window 배열 dict (배치) → 조건 벡터 (B, cond_dim) (self.device). plan()과 같은 정규화·지도 입력."""
        x = torch.from_numpy(((window_features(windows) - self.mean) / self.std).astype(np.float32)).to(self.device)
        m = torch.from_numpy(np.ascontiguousarray(windows["map"])[:, None]).to(self.device) if self.use_map else None
        return self.model.encode(x, m)

    @torch.no_grad()
    def decode(self, c: torch.Tensor, z0: torch.Tensor) -> np.ndarray:
        """조건 벡터 (B, cond_dim)와 시작 잡음 (B, latent_dim) → 경로 (B, K, 2) [m] ego frame (잡음 공간 RL의 행동 → 경로)."""
        return self.model.decode(c, z0.to(self.device), steps=self.steps).cpu().numpy()

    @property
    def latent_dim(self) -> int:
        return self.model.latent_dim


def load_planner(cfg: dict | str | Path, device: str = "cpu") -> Planner:
    """cfg: configs/stage5/planner.yaml 내용 또는 경로."""
    if not isinstance(cfg, dict):
        with open(cfg) as f:
            cfg = yaml.safe_load(f)
    run = Path(cfg["run"])
    with open(run / "config.yaml") as f:
        rcfg = yaml.safe_load(f)
    with open(run / rcfg["sdd_config"]) as f:
        sdd = yaml.safe_load(f)
    norm = np.load(run / "models" / f"{cfg['train_set']}_norm.npz")
    k = int(sdd["windows"]["future"])
    dt = 1.0 / float(sdd["windows"]["hz"])
    variant = cfg.get("variant", cfg["train_set"])
    spec = next((v for v in rcfg.get("variants", []) if v["name"] == variant), {})
    use_map = bool(spec.get("map", False))
    y_dummy = torch.zeros(2, k, 2)  # 출력 정규화 buffer는 체크포인트에서 덮어씀
    model = build_planner("flow", rcfg["model"] | {"use_map": use_map}, len(norm["mean"]), y_dummy, sdd["feasibility"], dt)
    if use_map:  # MapCNN의 LazyLinear 크기를 정한다 (지도 조각 크기 = sdd 설정 map.crop.hw)
        h, w = sdd["map"]["crop"]["hw"]
        with torch.no_grad():
            model.encode(torch.zeros(1, len(norm["mean"])), torch.zeros(1, 1, h, w))
    state = torch.load(run / "models" / f"{variant}_s{cfg['seed']}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    sp = cfg.get("sampling", rcfg["sampling"])
    return Planner(model.to(device).eval(), norm["mean"], norm["std"], int(sp["n_samples"]), int(sp["steps"]),
                   cfg.get("select", "densest"), int(cfg.get("densest_k", 5)), dt, device, use_map)
