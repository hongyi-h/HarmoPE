"""
Box supervision module: convert bounding boxes to training targets.

Supports three modes:
  - ``hard``:  binary mask inside the box.
  - ``soft``:  center-weighted soft mask (center high, boundary low).
  - ``gaussian``:  Gaussian-shaped soft mask centred on the box.

Also provides box-level loss helpers and box-transform utilities.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


# ======================================================================
# Box → target generation
# ======================================================================

def box_to_hard_mask(
    box: np.ndarray,
    H: int,
    W: int,
) -> np.ndarray:
    """Convert a single box [x1, y1, x2, y2] to a binary mask.

    Returns:
        (H, W) float32 array with 1.0 inside the box.
    """
    mask = np.zeros((H, W), dtype=np.float32)
    x1, y1, x2, y2 = int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    mask[y1:y2, x1:x2] = 1.0
    return mask


def box_to_soft_mask(
    box: np.ndarray,
    H: int,
    W: int,
    center_ratio: float = 0.6,
    boundary_value: float = 0.5,
) -> np.ndarray:
    """Convert a box to a center-weighted soft mask.

    The inner *center_ratio* fraction of the box receives value 1.0,
    the remaining boundary band receives *boundary_value*.

    Returns:
        (H, W) float32 array.
    """
    mask = np.zeros((H, W), dtype=np.float32)
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = x2 - x1  # box width
    bh = y2 - y1  # box height

    if bw <= 0 or bh <= 0:
        return mask

    # Full box region gets boundary_value
    ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    ix1, iy1 = max(0, ix1), max(0, iy1)
    ix2, iy2 = min(W, ix2), min(H, iy2)
    mask[iy1:iy2, ix1:ix2] = boundary_value

    # Centre region gets 1.0
    margin_x = bw * (1.0 - center_ratio) / 2.0
    margin_y = bh * (1.0 - center_ratio) / 2.0
    cx1 = int(round(x1 + margin_x))
    cy1 = int(round(y1 + margin_y))
    cx2 = int(round(x2 - margin_x))
    cy2 = int(round(y2 - margin_y))
    cx1, cy1 = max(0, cx1), max(0, cy1)
    cx2, cy2 = min(W, cx2), min(H, cy2)
    if cx2 > cx1 and cy2 > cy1:
        mask[cy1:cy2, cx1:cx2] = 1.0

    return mask


def box_to_gaussian_mask(
    box: np.ndarray,
    H: int,
    W: int,
    sigma_scale: float = 0.3,
) -> np.ndarray:
    """Convert a box to a Gaussian-shaped soft mask centred on the box.

    Returns:
        (H, W) float32 array with values in [0, 1].
    """
    mask = np.zeros((H, W), dtype=np.float32)
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    sx = max((x2 - x1) * sigma_scale, 1.0)
    sy = max((y2 - y1) * sigma_scale, 1.0)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gauss = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    # clip to box region only
    bx1, by1, bx2, by2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    bx1, by1 = max(0, bx1), max(0, by1)
    bx2, by2 = min(W, bx2), min(H, by2)
    mask[by1:by2, bx1:bx2] = gauss[by1:by2, bx1:bx2]
    return mask


def boxes_to_target(
    boxes: np.ndarray,
    H: int,
    W: int,
    mode: str = "soft",
    center_ratio: float = 0.6,
    boundary_value: float = 0.5,
    expansion_px: int = 0,
    shrink_px: int = 0,
) -> np.ndarray:
    """Convert multiple boxes to a combined target mask.

    Args:
        boxes: (N, 4) array of [x1, y1, x2, y2].
        H, W: Output mask dimensions.
        mode: "hard", "soft", or "gaussian".
        center_ratio: For soft mode.
        boundary_value: For soft mode.
        expansion_px: Pixels to expand each box.
        shrink_px: Pixels to shrink each box.

    Returns:
        (H, W) float32 combined mask (max over all boxes).
    """
    combined = np.zeros((H, W), dtype=np.float32)

    for box in boxes:
        b = box.copy()
        # Apply expansion / shrink
        if expansion_px > 0:
            b[0] -= expansion_px; b[1] -= expansion_px
            b[2] += expansion_px; b[3] += expansion_px
        if shrink_px > 0:
            b[0] += shrink_px; b[1] += shrink_px
            b[2] -= shrink_px; b[3] -= shrink_px
        # Clip
        b[0] = max(0, b[0]); b[1] = max(0, b[1])
        b[2] = min(W, b[2]); b[3] = min(H, b[3])

        if mode == "hard":
            m = box_to_hard_mask(b, H, W)
        elif mode == "gaussian":
            m = box_to_gaussian_mask(b, H, W)
        else:  # soft
            m = box_to_soft_mask(b, H, W, center_ratio, boundary_value)

        combined = np.maximum(combined, m)

    return combined


# ======================================================================
# Box-level loss helpers
# ======================================================================

def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    box_mask: torch.Tensor,
) -> torch.Tensor:
    """BCE loss computed only within bounding-box regions.

    Args:
        logits: (B, 1, H, W).
        targets: (B, 1, H, W) box-derived targets.
        box_mask: (B, 1, H, W) binary mask of box regions.

    Returns:
        Scalar loss.
    """
    import torch.nn.functional as F
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    loss = (loss * box_mask).sum() / (box_mask.sum() + 1e-6)
    return loss
