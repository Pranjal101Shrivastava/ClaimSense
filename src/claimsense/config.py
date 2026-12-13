"""Paths, parameters, seeding and device selection shared by every stage."""
from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(os.environ.get("CLAIMSENSE_ROOT", Path(__file__).resolve().parents[2]))
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS = REPORTS / "metrics"
POLICY_CORPUS = ROOT / "docs" / "policy_corpus"
TB_LOGS = ROOT / "runs"
SAMPLES = ROOT / "app" / "samples"

for _p in (DATA_RAW, DATA_PROCESSED, MODELS, FIGURES, METRICS):
    _p.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

try:  # optional: a local .env with GEMINI_API_KEY (never committed)
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


@lru_cache(maxsize=1)
def params() -> dict:
    with open(ROOT / "params.yaml") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int | None = None) -> int:
    seed = params()["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
    return seed


def device():
    """CLAIMSENSE_DEVICE overrides; otherwise CUDA (Colab) > Apple MPS > CPU."""
    import torch

    forced = os.environ.get("CLAIMSENSE_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def quick_mode() -> bool:
    """CLAIMSENSE_QUICK=1 shrinks every stage so CI can exercise the whole pipeline in minutes."""
    return os.environ.get("CLAIMSENSE_QUICK", "0") == "1"


def write_json(path: Path, obj) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable))


def read_json(path: Path):
    import json

    return json.loads(Path(path).read_text())


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
