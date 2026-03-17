"""
Ablation configuration helper.

Loads ablation.yaml and yields (name, cfg) pairs for each ablation variant.
"""

from __future__ import annotations

from typing import Dict, Generator, Tuple

from ..utils.config import load_config, _deep_merge


def iter_ablations(ablation_yaml: str) -> Generator[Tuple[str, dict], None, None]:
    """Iterate over ablation configurations defined in *ablation_yaml*.

    The YAML file is expected to have a top-level ``ablations`` dict where
    each key is a run name and each value is a partial config that overrides
    the base config.

    Yields:
        (run_name, merged_config) tuples.
    """
    cfg = load_config(ablation_yaml)
    ablations = cfg.pop("ablations", {})

    for run_name, overrides in ablations.items():
        import copy
        run_cfg = copy.deepcopy(cfg)
        _deep_merge(run_cfg, overrides)
        yield run_name, run_cfg
