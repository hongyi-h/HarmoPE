"""
Config utility: load YAML configs with inheritance (_base_) support.
"""

import copy
import yaml
from pathlib import Path
from typing import Any, Dict, Optional


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (in-place) and return *base*."""
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load a YAML config file.

    Supports single-level ``_base_`` inheritance: if the YAML contains a
    ``_base_`` key the referenced file (relative to the same directory) is
    loaded first and then overridden by the current file.

    Args:
        path: Path to the YAML config file.
        overrides: Optional dict of dot-separated key overrides,
                   e.g. ``{"training.lr": 3e-4}``.

    Returns:
        Merged configuration dictionary.
    """
    path = Path(path)
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    # Handle _base_ inheritance
    if "_base_" in cfg:
        base_path = path.parent / cfg.pop("_base_")
        base_cfg = load_config(str(base_path))
        cfg = _deep_merge(base_cfg, cfg)

    # Apply CLI overrides
    if overrides:
        for dotkey, val in overrides.items():
            keys = dotkey.split(".")
            d = cfg
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            d[keys[-1]] = val

    return cfg


def flat_config(cfg: dict, prefix: str = "") -> Dict[str, Any]:
    """Flatten nested config dict into dot-separated keys (useful for wandb)."""
    items: Dict[str, Any] = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.update(flat_config(v, key))
        else:
            items[key] = v
    return items


def cfg_get(cfg: dict, dotkey: str, default: Any = None) -> Any:
    """Get a value from a nested dict using a dot-separated key."""
    keys = dotkey.split(".")
    d = cfg
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default
    return d
