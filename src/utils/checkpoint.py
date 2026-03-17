"""
Checkpoint utility: save / load model checkpoints with resume support.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    epoch: int = 0,
    best_metric: float = 0.0,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a training checkpoint.

    Args:
        path: File path to save.
        model: Model with state_dict.
        optimizer: Optional optimiser.
        scheduler: Optional LR scheduler.
        scaler: Optional AMP GradScaler.
        epoch: Current epoch number.
        best_metric: Best validation metric so far.
        extra: Any additional data to store.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state_dict": model.state_dict(),
    }
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler_state_dict"] = scaler.state_dict()
    if extra:
        state.update(extra)
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    """Load a training checkpoint and restore states.

    Returns:
        The full checkpoint dict (so callers can read epoch, best_metric, etc.).
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return ckpt
