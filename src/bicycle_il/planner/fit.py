"""SDD window로 경로 예측 모델을 학습하는 공용 함수: 입력 특징, 장면 단위 분할, 조기 종료 학습 (4a 진단, 4b 기준선)."""

from __future__ import annotations

import math

import numpy as np
import torch

N_CLASSES = 6  # bicycle_il.data.sdd.LABELS


def window_features(d: dict) -> np.ndarray:
    """window 배열(bicycle_il.data.windows.stack 결과) → (n, D) float32.

    과거 위치 16 + ego 상태 3 + goal 2 + 주변 agent 과거 위치 128 · 시점별 유효 64 · 있음 8 · 클래스 one-hot 48 = 269
    """
    n = len(d["past"])
    onehot = np.eye(N_CLASSES, dtype=np.float32)[d["nb_class"]] * d["nb_mask"][..., None]
    return np.concatenate([d["past"].reshape(n, -1), d["ego_state"], d["goal"], d["nb_past"].reshape(n, -1),
                           d["nb_past_valid"].reshape(n, -1), d["nb_mask"], onehot.reshape(n, -1)], axis=1).astype(np.float32)


def split_by_scene(scene: np.ndarray, video: np.ndarray, test_target: float, val_fraction: float, seed: int = 0,
                   test_scene: str | None = None):
    """장면 단위 분할. test = window 비율이 test_target에 가장 가까운 장면 하나, val = 나머지 장면의 영상 val_fraction.

    scene, video: (n,) window별 장면 이름·영상 번호. test_scene을 주면 그 장면을 test로 (데이터 필터가 바뀌어도 같은 test).
    → (test 장면, 장면별 비율, train·val·test 마스크, val 영상 번호)
    """
    frac = {s: float(np.mean(scene == s)) for s in sorted(set(scene))}
    if test_scene is None:
        test_scene = min(frac, key=lambda s: abs(frac[s] - test_target))
    is_te = scene == test_scene
    train_videos = sorted(set(video[~is_te].tolist()))
    n_val = max(1, int(round(val_fraction * len(train_videos))))
    val_videos = set(np.random.default_rng(seed).choice(train_videos, n_val, replace=False).tolist())
    is_va = ~is_te & np.isin(video, list(val_videos))
    return test_scene, frac, ~is_te & ~is_va, is_va, is_te, val_videos


def stratified_group_parts(groups: np.ndarray, strata: np.ndarray, n_parts: int, seed: int = 0) -> np.ndarray:
    """window별 group(녹화 번호) (n,), stratum(변형 이름) (n,) → window별 part 번호 (n,) ∈ [0, n_parts).

    같은 group의 window는 모두 같은 part(겹치는 window가 train과 test에 나뉘지 않게). stratum마다 group 순서를 섞어
    part에 돌아가며 배정해서 part마다 stratum 비율이 비슷하다. group마다 stratum이 하나라고 가정한다.
    """
    rng = np.random.default_rng(seed)
    part_of = {}
    offset = 0
    for st in sorted(set(strata.tolist())):
        gs = np.array(sorted(set(groups[strata == st].tolist())))
        rng.shuffle(gs)
        for i, g in enumerate(gs):
            part_of[g] = (offset + i) % n_parts
        offset += len(gs)  # 다음 stratum은 이어서 배정 (작은 stratum이 늘 part 0부터 채우지 않게)
    return np.array([part_of[g] for g in groups.tolist()])


def fit(model, x_tr, y_tr, x_va, y_va, mc: dict, seed: int, val_metric, m_tr=None, m_va=None,
        device: str | torch.device = "cpu") -> tuple[torch.nn.Module, dict]:
    """AdamW + cosine, 기울기 자르기 1.0. epoch마다 val_metric을 재서 가장 좋은 가중치로 돌려준다.

    지도 m_tr·m_va (N, 1, H, W)가 있으면 model.loss(x, y, m), val_metric(model, x, y, m)로 부른다.
    mc["patience"]가 있으면 val이 그 epoch 수만큼 나아지지 않을 때 멈춘다. 텐서는 device로 옮겨 학습한다.
    mc["ema_decay"]가 있으면 가중치의 지수이동평균(EMA)을 따로 두고, val 평가와 반환을 EMA 가중치로 한다
    (생성 모델에서 표본 품질을 안정시키는 표준 기법).
    """
    torch.manual_seed(seed)
    model = model.to(device)
    to = lambda t: None if t is None else t.to(device)  # noqa: E731
    x_tr, y_tr, x_va, y_va, m_tr, m_va = map(to, (x_tr, y_tr, x_va, y_va, m_tr, m_va))
    with torch.no_grad():  # LazyLinear 같은 지연 초기화 층의 크기를 정한다
        model.loss(x_tr[:2], y_tr[:2], *(() if m_tr is None else (m_tr[:2],)))
    opt = torch.optim.AdamW(model.parameters(), lr=mc["lr"], weight_decay=mc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, mc["epochs"])
    g = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, hist = math.inf, None, 0, []
    patience = mc.get("patience")
    ema_decay = mc.get("ema_decay")
    ema = {k: t.detach().clone() for k, t in model.state_dict().items()} if ema_decay else None
    for ep in range(mc["epochs"]):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g).to(device)
        for i in range(0, len(perm), mc["batch_size"]):
            b = perm[i:i + mc["batch_size"]]
            opt.zero_grad()
            model.loss(x_tr[b], y_tr[b], *(() if m_tr is None else (m_tr[b],))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for k, t in model.state_dict().items():
                        if t.dtype.is_floating_point:
                            ema[k].mul_(ema_decay).add_(t.detach(), alpha=1 - ema_decay)
                        else:
                            ema[k].copy_(t)
        sched.step()
        model.eval()
        live = None
        if ema is not None:  # val은 EMA 가중치로
            live = {k: t.detach().clone() for k, t in model.state_dict().items()}
            model.load_state_dict(ema)
        with torch.no_grad():
            v = float(val_metric(model, x_va, y_va) if m_va is None else val_metric(model, x_va, y_va, m_va))
        hist.append(v)
        if v < best:
            best, best_ep, best_state = v, ep, {k: t.detach().clone() for k, t in model.state_dict().items()}
        if live is not None:
            model.load_state_dict(live)
        if patience and ep - best_ep >= patience:
            break
    model.load_state_dict(best_state)
    return model, {"best_val": best, "best_epoch": best_ep, "epochs_run": ep + 1, "val_curve": hist[:: max(1, len(hist) // 50)]}
