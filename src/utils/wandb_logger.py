"""
Weights & Biases logger: unified wandb integration.

All wandb calls are funnelled through this module so that the rest of the
codebase stays independent of wandb.  When wandb is disabled the logger
becomes a no-op.
"""

from __future__ import annotations

import atexit
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np


class WandbLogger:
    """Thin wrapper around wandb with safe init / finish and no-op fallback."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        enabled: bool = True,
    ):
        """Initialise the logger.

        Args:
            cfg: Full project config dict.  Wandb-specific keys are read from
                 ``cfg["wandb"]``.
            enabled: Master switch.  If False, all methods become no-ops.
        """
        self._enabled = enabled
        self._run = None

        wcfg = cfg.get("wandb", {})
        if not enabled or not wcfg.get("use_wandb", False):
            self._enabled = False
            return

        mode = wcfg.get("mode", "online")
        if mode == "disabled":
            self._enabled = False
            return

        try:
            import wandb  # noqa: F811

            self._wandb = wandb
            self._run = wandb.init(
                project=wcfg.get("project", "HarmoPE"),
                entity=wcfg.get("entity"),
                name=wcfg.get("run_name"),
                group=wcfg.get("group"),
                tags=wcfg.get("tags", []),
                notes=wcfg.get("notes"),
                mode=mode,
                config=cfg,
                reinit=True,
            )
            if wcfg.get("watch_model", False):
                self._watch_requested = True
            else:
                self._watch_requested = False

            # ensure run finishes even on unexpected exit
            atexit.register(self.finish)
        except Exception as e:
            print(f"[WandbLogger] Failed to initialise wandb: {e}")
            self._enabled = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    def watch_model(self, model: Any, log: str = "gradients", log_freq: int = 100) -> None:
        """Call wandb.watch on the model (only if requested in config)."""
        if not self._enabled or not self._watch_requested:
            return
        try:
            self._wandb.watch(model, log=log, log_freq=log_freq)
        except Exception:
            pass

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log scalar metrics."""
        if not self._enabled:
            return
        try:
            self._wandb.log(metrics, step=step)
        except Exception:
            pass

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_metrics: Dict[str, float],
        lr: float,
        source_losses: Optional[Dict[str, float]] = None,
    ) -> None:
        """Log standard epoch-level metrics."""
        if not self._enabled:
            return
        payload: Dict[str, Any] = {
            "epoch": epoch,
            "train/loss": train_loss,
            "val/loss": val_loss,
            "lr": lr,
        }
        for k, v in val_metrics.items():
            payload[f"val/{k}"] = v
        if source_losses:
            for k, v in source_losses.items():
                payload[f"train/{k}"] = v
        self.log(payload, step=epoch)

    def log_best_metric(self, name: str, value: float, epoch: int) -> None:
        """Log a new best validation metric."""
        if not self._enabled:
            return
        self.log({f"best/{name}": value, "best/epoch": epoch})

    def log_image(
        self,
        key: str,
        figure: Union[plt.Figure, np.ndarray],
        caption: str = "",
        step: Optional[int] = None,
    ) -> None:
        """Log an image (matplotlib figure or numpy array)."""
        if not self._enabled:
            return
        try:
            img = self._wandb.Image(figure, caption=caption)
            self._wandb.log({key: img}, step=step)
            # close figure to free memory
            if isinstance(figure, plt.Figure):
                plt.close(figure)
        except Exception:
            pass

    def log_config(self, cfg: Dict[str, Any]) -> None:
        """Update the run config (useful for recording ablation overrides)."""
        if not self._enabled:
            return
        try:
            self._wandb.config.update(cfg, allow_val_change=True)
        except Exception:
            pass

    def finish(self) -> None:
        """Safely finish the wandb run."""
        if not self._enabled or self._run is None:
            return
        try:
            self._wandb.finish()
        except Exception:
            pass
        self._run = None
