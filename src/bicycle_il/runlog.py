"""실행 기록 유틸.

규약: outputs/<stage>/<YYYYMMDD_HHMMSS>_<name>/ 아래에
config.yaml, env.json, metrics.json, figures/ 를 남긴다. 시각은 KST.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

KST = ZoneInfo("Asia/Seoul")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None  # 커밋이 아직 없거나 git이 없는 환경


def collect_env(seed: int | None = None, device: str = "cpu") -> dict:
    import numpy
    import scipy
    import torch

    status = _git("status", "--porcelain")
    return {
        "timestamp_kst": datetime.now(KST).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "device": device,
        "seed": seed,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
    }


def make_run_dir(
    stage: str,
    name: str,
    config: dict,
    seed: int | None = None,
    device: str = "cpu",
    root: str | Path = "outputs",
) -> Path:
    """실행 폴더를 만들고 config.yaml, env.json을 저장한 뒤 경로를 돌려준다."""
    ts = datetime.now(KST).strftime("%Y%m%d_%H%M%S")
    run = Path(root) / stage / f"{ts}_{name}"
    (run / "figures").mkdir(parents=True, exist_ok=False)
    with open(run / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    with open(run / "env.json", "w") as f:
        json.dump(collect_env(seed=seed, device=device), f, indent=2, ensure_ascii=False)
    return run


def save_metrics(run: Path, metrics: dict) -> None:
    """JSON으로 바꿀 수 없는 값(외부 라이브러리 타입 등)은 문자열로 저장한다. 먼저 문자열로 만든 뒤 써서
    중간에 실패해 파일이 잘리는 일이 없게 한다."""
    text = json.dumps(metrics, indent=2, ensure_ascii=False, default=str)
    with open(run / "metrics.json", "w") as f:
        f.write(text)
