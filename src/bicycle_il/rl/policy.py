"""rsl_rl 체크포인트의 actor를 Isaac 없이 불러 결정적 행동을 낸다 (Mac MuJoCo 평가, 3단계 teacher 라벨용).

rsl-rl-lib 5.5.1 소스(models/mlp_model.py, modules/normalization.py, modules/distribution.py)로 확인한 구조:
    체크포인트 dict의 actor_state_dict
        obs_normalizer._mean, _std   (1, obs_dim)
        mlp.{0, 2, 4, ...}.weight/bias   Linear 층. 사이에 활성화 함수(기본 ELU), 마지막 층은 선형
        distribution.std_param   (act_dim,) 탐색 노이즈. 결정적 행동에는 쓰지 않는다
    정규화: (x − mean) / (std + eps), eps = 1e-2 (EmpiricalNormalization 기본값)
    Gaussian 분포의 결정적 출력 = MLP 출력 그대로 (평균, tanh 없음). 범위 자르기는 환경이 한다

텐서: obs (N, obs_dim) → action (N, act_dim), float32, CPU.

3단계 증류 student (StudentPolicy): rsl_rl Distillation 체크포인트의 student_state_dict (algorithms/distillation.py save)
    MLP student (MLPModel): 위와 같은 키
    GRU student (RNNModel, models/rnn_model.py + modules/rnn.py): 정규화 → GRU → MLP
        rnn.rnn.{weight_ih, weight_hh, bias_ih, bias_hh}_l{k}   torch nn.GRU 그대로 (RNN 래퍼 안의 self.rnn)
        추론: 정책 step마다 GRU를 한 step 진행하고 은닉 상태를 이어 간다. 에피소드가 끝나면 0으로 (rsl_rl RNN.reset)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def _mlp_from_state_dict(sd: dict[str, torch.Tensor], activation: str) -> tuple[nn.Sequential, set[str]]:
    """mlp.{i}.weight/bias (Linear 층, 사이에 활성화, 마지막 층 선형) → (nn.Sequential, 쓴 키)."""
    idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    if not idx:
        raise ValueError("state dict에 mlp.*.weight가 없다")
    act = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}[activation]
    layers: list[nn.Module] = []
    used: set[str] = set()
    for j, i in enumerate(idx):
        w = sd[f"mlp.{i}.weight"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(sd[f"mlp.{i}.bias"])
        used |= {f"mlp.{i}.weight", f"mlp.{i}.bias"}
        layers.append(lin)
        if j < len(idx) - 1:
            layers.append(act())
    return nn.Sequential(*layers), used


class ActorMLP(nn.Module):
    def __init__(self, actor_state_dict: dict[str, torch.Tensor], activation: str = "elu", eps: float = 1e-2):
        super().__init__()
        sd = {k: v.detach().to(torch.float32).cpu() for k, v in actor_state_dict.items()}
        self.mlp, _ = _mlp_from_state_dict(sd, activation)
        obs_dim = self.mlp[0].in_features
        mean = sd.get("obs_normalizer._mean", torch.zeros(1, obs_dim))
        std = sd.get("obs_normalizer._std", torch.ones(1, obs_dim) - eps)  # 정규화가 없으면 항등
        self.register_buffer("mean", mean.reshape(1, obs_dim))
        self.register_buffer("std", std.reshape(1, obs_dim))
        self.eps = eps

    @property
    def obs_dim(self) -> int:
        return self.mlp[0].in_features

    @property
    def act_dim(self) -> int:
        return self.mlp[-1].out_features

    @classmethod
    def from_checkpoint(cls, path: str | Path, **kw) -> "ActorMLP":
        """rsl_rl 체크포인트(model_*.pt). 텐서만 읽는다(weights_only, 임의 코드 실행 없음)."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        return cls(ck["actor_state_dict"], **kw).eval()

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp((obs.to(torch.float32) - self.mean) / (self.std + self.eps))


class StudentPolicy(nn.Module):
    """rsl_rl 증류 student (MLP 또는 GRU)의 결정적 행동 (평균). obs (N, obs_dim) float32 → action (N, act_dim).

    GRU면 은닉 상태 (layers, N, hidden)를 step 사이에 이어 간다. 에피소드 시작에 reset()(전부) 또는 reset(ids)를 부른다.
    state dict의 키를 다 쓰지 못하면(구조가 다르면) ValueError. 탐색 잡음(distribution.*)과 정규화 통계 일부는 쓰지 않는다.
    """

    _IGNORED = ("distribution.", "obs_normalizer._var", "obs_normalizer.count")

    def __init__(self, student_state_dict: dict[str, torch.Tensor], activation: str = "elu", eps: float = 1e-2):
        super().__init__()
        sd = {k: v.detach().to(torch.float32).cpu() for k, v in student_state_dict.items()}
        self.mlp, used = _mlp_from_state_dict(sd, activation)
        layers = sorted({int(k.rsplit("_l", 1)[1]) for k in sd if k.startswith("rnn.rnn.weight_ih_l")})
        self.gru: nn.GRU | None = None
        if layers:
            w_ih, w_hh = sd["rnn.rnn.weight_ih_l0"], sd["rnn.rnn.weight_hh_l0"]
            hidden = w_hh.shape[1]
            if w_ih.shape[0] != 3 * hidden:
                raise ValueError(f"GRU가 아니다 (weight_ih {tuple(w_ih.shape)}, hidden {hidden}). LSTM은 지원하지 않음")
            self.gru = nn.GRU(w_ih.shape[1], hidden, num_layers=len(layers))
            keys = {f"{n}_l{k}" for k in layers for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")}
            self.gru.load_state_dict({k: sd[f"rnn.rnn.{k}"] for k in keys})
            used |= {f"rnn.rnn.{k}" for k in keys}
            if self.mlp[0].in_features != hidden:
                raise ValueError(f"GRU hidden {hidden} ≠ MLP 입력 {self.mlp[0].in_features}")
        obs_dim = self.gru.input_size if self.gru is not None else self.mlp[0].in_features
        mean = sd.get("obs_normalizer._mean", torch.zeros(1, obs_dim))
        std = sd.get("obs_normalizer._std", torch.ones(1, obs_dim) - eps)
        used |= {"obs_normalizer._mean", "obs_normalizer._std"}
        left = [k for k in sd if k not in used and not k.startswith(self._IGNORED)]
        if left:
            raise ValueError(f"쓰지 못한 state dict 키 (구조가 다름): {left}")
        self.register_buffer("mean", mean.reshape(1, obs_dim))
        self.register_buffer("std", std.reshape(1, obs_dim))
        self.eps = eps
        self.h: torch.Tensor | None = None  # GRU 은닉 상태 (layers, N, hidden)

    @property
    def obs_dim(self) -> int:
        return self.mean.shape[1]

    @property
    def act_dim(self) -> int:
        return self.mlp[-1].out_features

    @property
    def is_recurrent(self) -> bool:
        return self.gru is not None

    @classmethod
    def from_checkpoint(cls, path: str | Path, **kw) -> "StudentPolicy":
        """rsl_rl 증류 체크포인트(model_*.pt)의 student_state_dict. 텐서만 읽는다(weights_only)."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if "student_state_dict" not in ck:
            raise ValueError(f"{path}: student_state_dict 없음 (증류 체크포인트가 아님). 키 {list(ck)}")
        return cls(ck["student_state_dict"], **kw).eval()

    def reset(self, ids: torch.Tensor | None = None) -> None:
        """ids의 은닉 상태를 0으로 (None이면 전부 = 다음 forward에서 0부터)."""
        if self.h is None or ids is None:
            self.h = None
        else:
            self.h[:, ids] = 0.0

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = (obs.to(torch.float32) - self.mean) / (self.std + self.eps)
        if self.gru is not None:
            out, self.h = self.gru(z[None], self.h)  # (1, N, hidden): 시간 길이 1
            z = out[0]
        return self.mlp(z)


def verify_checkpoint(path: str | Path, seed: int | None = None, experiment: str | None = None,
                      sha256_prefix: str | None = None) -> dict:
    """체크포인트가 기대한 학습 실행의 것인지 확인한다 (실행 폴더 이름은 시작 시각이라 seed를 알 수 없음).

    같은 폴더의 params/agent.yaml에서 맨 위 seed·experiment_name 줄을 읽고(파이썬 tag가 있어 yaml로 읽지 않음),
    파일 sha256 앞자리를 비교한다. 주지 않은 항목은 건너뛴다. 다르면 ValueError. → {seed, experiment, sha256}
    """
    import hashlib
    import re

    path = Path(path)
    text = (path.parent / "params" / "agent.yaml").read_text()
    m_seed = re.search(r"^seed:\s*(\d+)\s*$", text, re.M)
    m_exp = re.search(r"^experiment_name:\s*(\S+)\s*$", text, re.M)
    info = {"seed": int(m_seed.group(1)) if m_seed else None, "experiment": m_exp.group(1) if m_exp else None,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if seed is not None and info["seed"] != seed:
        raise ValueError(f"{path}: seed {info['seed']} ≠ 기대 {seed}")
    if experiment is not None and info["experiment"] != experiment:
        raise ValueError(f"{path}: 실험 {info['experiment']} ≠ 기대 {experiment}")
    if sha256_prefix is not None and not info["sha256"].startswith(sha256_prefix):
        raise ValueError(f"{path}: sha256 {info['sha256'][:16]} ≠ 기대 {sha256_prefix}")
    return info


def find_distill_checkpoints(runs: str | Path, prefix: str, variants: list[str]) -> dict[str, Path]:
    """rsl_rl 로그 폴더에서 변형마다 <runs>/<prefix>_<변형>/<시각>/model_<k>.pt 중 (k, 폴더 이름)이 가장 큰 것.

    smoke 실행(iteration 몇 개)은 k가 작아 자연히 빠진다. 없는 변형은 결과에 없다."""
    found = {}
    for v in variants:
        best = None
        for f in (Path(runs) / f"{prefix}_{v}").glob("*/model_*.pt"):
            key = (int(f.stem.split("_")[1]), f.parent.name)
            if best is None or key > best[0]:
                best = (key, f)
        if best is not None:
            found[v] = best[1]
    return found
