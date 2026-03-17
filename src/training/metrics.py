"""
Evaluation metrics for PE segmentation.

All metrics operate on numpy arrays and expect binary masks (0/1) unless
stated otherwise.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def dice_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Compute Dice coefficient between binary arrays."""
    pred_f = pred.flatten().astype(np.float64)
    target_f = target.flatten().astype(np.float64)
    intersection = (pred_f * target_f).sum()
    return float((2.0 * intersection + smooth) / (pred_f.sum() + target_f.sum() + smooth))


def iou_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Compute Intersection over Union."""
    pred_f = pred.flatten().astype(np.float64)
    target_f = target.flatten().astype(np.float64)
    intersection = (pred_f * target_f).sum()
    union = pred_f.sum() + target_f.sum() - intersection
    return float((intersection + smooth) / (union + smooth))


def sensitivity(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Compute Sensitivity (Recall) = TP / (TP + FN)."""
    tp = ((pred == 1) & (target == 1)).sum()
    fn = ((pred == 0) & (target == 1)).sum()
    return float((tp + smooth) / (tp + fn + smooth))


def precision_score(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    """Compute Precision = TP / (TP + FP)."""
    tp = ((pred == 1) & (target == 1)).sum()
    fp = ((pred == 1) & (target == 0)).sum()
    return float((tp + smooth) / (tp + fp + smooth))


def hausdorff_95(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute 95th percentile Hausdorff distance.

    Returns 0.0 if both masks are empty.  Returns ``np.inf`` if one mask
    is empty and the other is not.
    """
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        return 0.0

    pred_b = pred.astype(bool)
    target_b = target.astype(bool)

    if not pred_b.any() and not target_b.any():
        return 0.0
    if not pred_b.any() or not target_b.any():
        return float("inf")

    # Surface distances
    pred_border = pred_b ^ (pred_b & np.roll(pred_b, 1, axis=0) & np.roll(pred_b, 1, axis=1))
    target_border = target_b ^ (target_b & np.roll(target_b, 1, axis=0) & np.roll(target_b, 1, axis=1))

    dt_pred = distance_transform_edt(~pred_b)
    dt_target = distance_transform_edt(~target_b)

    dist_pred_to_target = dt_target[pred_border]
    dist_target_to_pred = dt_pred[target_border]

    if len(dist_pred_to_target) == 0 or len(dist_target_to_pred) == 0:
        return 0.0

    all_dists = np.concatenate([dist_pred_to_target, dist_target_to_pred])
    return float(np.percentile(all_dists, 95))


def compute_metrics(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute all segmentation metrics.

    Args:
        pred: Predicted probability map or binary mask.
        target: Ground-truth binary mask.
        threshold: Threshold to binarise predictions if needed.

    Returns:
        Dict with dice, iou, sensitivity, precision, hd95.
    """
    if pred.max() > 1.0 or (pred.min() >= 0 and pred.max() <= 1.0 and not np.array_equal(pred, pred.astype(bool))):
        pred_bin = (pred > threshold).astype(np.float64)
    else:
        pred_bin = pred.astype(np.float64)
    target_bin = (target > 0.5).astype(np.float64)

    return {
        "dice": dice_score(pred_bin, target_bin),
        "iou": iou_score(pred_bin, target_bin),
        "sensitivity": sensitivity(pred_bin, target_bin),
        "precision": precision_score(pred_bin, target_bin),
        "hd95": hausdorff_95(pred_bin, target_bin),
    }
