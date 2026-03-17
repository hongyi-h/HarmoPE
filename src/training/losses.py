"""
Loss functions for PE segmentation.

Provides individual losses and a combined ``HarmonizedLoss`` that applies
source-aware weighting and per-supervision-type loss computation.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Individual losses
# ======================================================================

class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            logits: (B, 1, H, W) raw logits.
            targets: (B, 1, H, W) ground-truth / soft targets.
            weight: (B, 1, H, W) optional per-pixel weight mask.
        """
        probs = torch.sigmoid(logits)
        if weight is not None:
            probs = probs * weight
            targets = targets * weight
        # flatten
        probs_f = probs.view(probs.size(0), -1)
        targets_f = targets.view(targets.size(0), -1)
        intersection = (probs_f * targets_f).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (probs_f.sum(dim=1) + targets_f.sum(dim=1) + self.smooth)
        return (1.0 - dice).mean()


class BCELoss(nn.Module):
    """Binary cross-entropy loss with logits, supporting per-pixel weighting."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        if weight is not None:
            loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            loss = (loss * weight).mean()
        else:
            loss = F.binary_cross_entropy_with_logits(logits, targets)
        return loss


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance.

    Args:
        alpha: Balancing factor.
        gamma: Modulating exponent.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        loss = focal_weight * bce
        if weight is not None:
            loss = loss * weight
        return loss.mean()


class ConsistencyLoss(nn.Module):
    """L2 consistency loss between teacher and student predictions."""

    def forward(self, student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        s_prob = torch.sigmoid(student_logits)
        t_prob = torch.sigmoid(teacher_logits)
        return F.mse_loss(s_prob, t_prob)


# ======================================================================
# Combined loss
# ======================================================================

class CombinedLoss(nn.Module):
    """Weighted combination of Dice + BCE + Focal losses.

    Used per supervision source (strong / box / weak) with different
    target types and weight maps.

    Args:
        dice_weight: Weight for Dice loss.
        bce_weight: Weight for BCE loss.
        focal_weight: Weight for Focal loss (0 = disabled).
        focal_alpha: Focal loss alpha.
        focal_gamma: Focal loss gamma.
    """

    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 0.5,
        focal_weight: float = 0.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight

        self.dice = DiceLoss()
        self.bce = BCELoss()
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma) if focal_weight > 0 else None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
        if self.dice_weight > 0:
            loss = loss + self.dice_weight * self.dice(logits, targets, weight)
        if self.bce_weight > 0:
            loss = loss + self.bce_weight * self.bce(logits, targets, weight)
        if self.focal is not None and self.focal_weight > 0:
            loss = loss + self.focal_weight * self.focal(logits, targets, weight)
        return loss


# ======================================================================
# Source-aware harmonized loss
# ======================================================================

class HarmonizedLoss(nn.Module):
    """Harmonized loss that handles mixed-supervision batches.

    For each sample in the batch, applies a per-source loss weighted by
    the sample's source weight and pixel confidence weight.

    Final batch loss:
        L = w_sup * mean(L_strong) + w_box * mean(L_box) + w_weak * mean(L_weak)
            + w_cons * L_consistency

    Args:
        cfg: Project config dict with ``loss.*`` and ``method.*`` keys.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        lcfg = cfg.get("loss", {})
        mcfg = cfg.get("method", {})

        self.base_loss = CombinedLoss(
            dice_weight=lcfg.get("dice_weight", 1.0),
            bce_weight=lcfg.get("bce_weight", 0.5),
            focal_weight=lcfg.get("focal_weight", 0.0),
            focal_alpha=lcfg.get("focal_alpha", 0.25),
            focal_gamma=lcfg.get("focal_gamma", 2.0),
        )
        self.consistency = ConsistencyLoss()

        self.strong_w = lcfg.get("strong_weight", 1.0)
        self.box_w = lcfg.get("box_weight", 0.6)
        self.weak_w = lcfg.get("weak_weight", 0.3)
        self.cons_w = lcfg.get("consistency_weight", 0.2)

        self.use_source_weighting = mcfg.get("use_source_aware_weighting", True)
        self.use_consistency = mcfg.get("use_consistency_loss", False)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        target_weights: torch.Tensor,
        sample_weights: torch.Tensor,
        supervisions: List[str],
        teacher_logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute harmonized loss.

        Args:
            logits: (B, 1, H, W) student predictions.
            targets: (B, 1, H, W) harmonized targets.
            target_weights: (B, 1, H, W) per-pixel confidence weights.
            sample_weights: (B,) per-sample source weights.
            supervisions: list of B strings ("strong"/"box"/"weak").
            teacher_logits: optional (B, 1, H, W) teacher predictions.

        Returns:
            Dict with "total", "strong_loss", "box_loss", "weak_loss",
            "consistency_loss".
        """
        device = logits.device
        B = logits.size(0)

        losses_by_type: Dict[str, List[torch.Tensor]] = {"strong": [], "box": [], "weak": []}

        for i in range(B):
            lg = logits[i:i+1]
            tgt = targets[i:i+1]
            tw = target_weights[i:i+1]
            sw = sample_weights[i] if self.use_source_weighting else 1.0
            stype = supervisions[i]

            sample_loss = self.base_loss(lg, tgt, tw) * sw
            if stype in losses_by_type:
                losses_by_type[stype].append(sample_loss)
            else:
                losses_by_type["weak"].append(sample_loss)

        total = torch.tensor(0.0, device=device)
        result: Dict[str, torch.Tensor] = {}

        for stype, weight in [("strong", self.strong_w), ("box", self.box_w), ("weak", self.weak_w)]:
            if losses_by_type[stype]:
                mean_loss = torch.stack(losses_by_type[stype]).mean()
                total = total + weight * mean_loss
                result[f"{stype}_loss"] = mean_loss.detach()
            else:
                result[f"{stype}_loss"] = torch.tensor(0.0, device=device)

        # Consistency loss
        if self.use_consistency and teacher_logits is not None:
            cons_loss = self.consistency(logits, teacher_logits)
            total = total + self.cons_w * cons_loss
            result["consistency_loss"] = cons_loss.detach()
        else:
            result["consistency_loss"] = torch.tensor(0.0, device=device)

        result["total"] = total
        return result
