"""Shared helpers for config loading, seeding, and I/O."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def project_root() -> Path:
    """Return the repository root (parent of ``src/``)."""
    # src/utils/__init__.py → parents[0]=utils, [1]=src, [2]=repo
    return Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML experiment config (defaults to ``configs/default.yaml``)."""
    cfg_path = Path(path) if path else project_root() / "configs" / "default.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Seed Python and NumPy RNGs for reproducible toy data."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if missing; return the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
