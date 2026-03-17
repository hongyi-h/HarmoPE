"""
Visualization utility: plot slices, masks, predictions, training curves.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_slice(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    pred: Optional[np.ndarray] = None,
    box: Optional[np.ndarray] = None,
    title: str = "",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot a single CT slice with optional mask, prediction, and bounding-box overlay.

    Args:
        image: 2-D array (H, W), normalised to [0,1].
        mask: Optional ground-truth mask (H, W).
        pred: Optional prediction mask (H, W).
        box: Optional bounding box [x1, y1, x2, y2].
        title: Plot title.
        save_path: If given, save figure to this path.

    Returns:
        Matplotlib Figure.
    """
    ncols = 1 + int(mask is not None) + int(pred is not None)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    idx = 0
    axes[idx].imshow(image, cmap="gray")
    axes[idx].set_title("Image")
    if box is not None:
        import matplotlib.patches as patches
        x1, y1, x2, y2 = box
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="lime", facecolor="none")
        axes[idx].add_patch(rect)
    axes[idx].axis("off")

    if mask is not None:
        idx += 1
        axes[idx].imshow(image, cmap="gray")
        axes[idx].imshow(mask, alpha=0.4, cmap="Reds")
        axes[idx].set_title("Ground Truth")
        axes[idx].axis("off")

    if pred is not None:
        idx += 1
        axes[idx].imshow(image, cmap="gray")
        axes[idx].imshow(pred, alpha=0.4, cmap="Blues")
        axes[idx].set_title("Prediction")
        axes[idx].axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot training / validation loss and metric curves.

    Args:
        history: Dict mapping metric names to lists of per-epoch values.
                 Expected keys include 'train_loss', 'val_loss', 'val_dice', etc.
        save_path: If given, save the figure.

    Returns:
        Matplotlib Figure.
    """
    loss_keys = [k for k in history if "loss" in k]
    metric_keys = [k for k in history if k not in loss_keys]

    ncols = int(bool(loss_keys)) + int(bool(metric_keys))
    if ncols == 0:
        ncols = 1
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    col = 0
    if loss_keys:
        for k in loss_keys:
            axes[col].plot(history[k], label=k)
        axes[col].set_xlabel("Epoch")
        axes[col].set_ylabel("Loss")
        axes[col].legend()
        axes[col].set_title("Loss Curves")
        col += 1

    if metric_keys:
        for k in metric_keys:
            axes[col].plot(history[k], label=k)
        axes[col].set_xlabel("Epoch")
        axes[col].set_ylabel("Metric")
        axes[col].legend()
        axes[col].set_title("Metric Curves")

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
        plt.close(fig)

    return fig


def make_wandb_image(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    pred: Optional[np.ndarray] = None,
    caption: str = "",
) -> "plt.Figure":
    """Create a matplotlib figure suitable for wandb.Image logging."""
    fig = plot_slice(image, mask=mask, pred=pred, title=caption)
    return fig
