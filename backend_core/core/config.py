"""Load ``configs/config.yaml`` and resolve every path against the repository root.

All tunable values (thresholds, paths, number of enrollment frames) live in the YAML
file, so changing a setting never requires a code edit (Technical Description, Section 3).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]          # .../Facial_Recognition_with_Emotion_and_Liveliness
DEFAULT_CONFIG = REPO_ROOT / "backend_core" / "configs" / "config.yaml"


def resolve_path(path: str | os.PathLike | None, root: Path = REPO_ROOT) -> Path | None:
    """Return an absolute path; relative paths are taken from the repository root."""
    if path is None:
        return None
    p = Path(os.path.expandvars(os.path.expanduser(str(path))))
    return p if p.is_absolute() else (root / p)


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | os.PathLike | None = None, overrides: dict[str, Any] | None = None) -> dict:
    """Read the YAML configuration.

    Args:
        path: config file; defaults to ``backend_core/configs/config.yaml`` or the
            ``FR_CONFIG`` environment variable.
        overrides: nested dictionary merged on top of the file (used by tests and scripts).
    """
    cfg_path = Path(path or os.environ.get("FR_CONFIG", DEFAULT_CONFIG))
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if overrides:
        cfg = _deep_update(copy.deepcopy(cfg), overrides)
    cfg["_config_file"] = str(cfg_path)
    return cfg


def select_device(name: str = "auto") -> str:
    """'auto' picks CUDA when available, otherwise CPU."""
    if name != "auto":
        return name
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:          # pragma: no cover
        return "cpu"
