"""
Label harmonization module.

Responsible for:
  1. Per-source target preparation (strong mask / box-derived / pseudo).
  2. Per-pixel confidence weight generation.
  3. Source-aware loss weight assignment.
  4. Supervision combination policy.

All harmonization logic lives here so it can be tested and ablated
independently of the trainer.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


class LabelHarmonizer:
    """Harmonise heterogeneous targets into unified soft labels.

    Args:
        cfg: Project config dict.
    """

    def __init__(self, cfg: dict):
        hcfg = cfg.get("harmonization", {})
        self.strong_conf = hcfg.get("strong_confidence", 1.0)
        self.box_conf = hcfg.get("box_confidence", 0.6)
        self.weak_conf = hcfg.get("weak_confidence", 0.3)
        self.unc_thresh = hcfg.get("uncertainty_threshold", 0.3)
        self.unc_min_w = hcfg.get("uncertainty_min_weight", 0.1)

        mcfg = cfg.get("method", {})
        self.enabled = mcfg.get("use_label_harmonization", True)
        self.use_source_weighting = mcfg.get("use_source_aware_weighting", True)

    # ------------------------------------------------------------------

    def harmonize_batch(
        self,
        targets: torch.Tensor,
        target_weights: torch.Tensor,
        supervisions: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply harmonization to a batch of targets.

        Modifies ``targets`` and ``target_weights`` in-place (or returns new
        tensors) based on supervision type.

        Args:
            targets: (B, 1, H, W) raw targets.
            target_weights: (B, 1, H, W) initial weight maps (all ones).
            supervisions: List of B supervision type strings.

        Returns:
            (harmonized_targets, harmonized_weights).
        """
        if not self.enabled:
            return targets, target_weights

        B = targets.size(0)
        h_targets = targets.clone()
        h_weights = target_weights.clone()

        for i in range(B):
            stype = supervisions[i]
            if stype == "strong":
                # Strong labels: full confidence
                h_weights[i] *= self.strong_conf
            elif stype == "box":
                # Box labels: scale confidence, reduce uncertainty at boundaries
                h_weights[i] *= self.box_conf
                # For soft box targets, reduce weight where target is ambiguous
                mask_vals = h_targets[i, 0]
                uncertain = (mask_vals > 0) & (mask_vals < 1.0)
                unc_weight = torch.where(
                    uncertain,
                    torch.full_like(mask_vals, self.box_conf * 0.5),
                    torch.ones_like(mask_vals),
                )
                h_weights[i, 0] *= unc_weight
            elif stype == "weak":
                # Pseudo labels: reduce confidence, especially in low-prob regions
                h_weights[i] *= self.weak_conf
                probs = h_targets[i, 0]
                low_conf = probs < self.unc_thresh
                unc_weight = torch.where(
                    low_conf,
                    torch.full_like(probs, self.unc_min_w),
                    torch.ones_like(probs),
                )
                h_weights[i, 0] *= unc_weight

        return h_targets, h_weights

    # ------------------------------------------------------------------

    def get_source_weight(self, supervision_type: str) -> float:
        """Return the scalar source weight for a given supervision type."""
        if not self.use_source_weighting:
            return 1.0
        return {
            "strong": self.strong_conf,
            "box": self.box_conf,
            "weak": self.weak_conf,
        }.get(supervision_type, 1.0)
