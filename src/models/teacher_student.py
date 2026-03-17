"""
Teacher–Student wrapper for semi-supervised / pseudo-label training.

Provides:
  - ``TeacherStudentWrapper``: manages two UNet2p5D instances with
    optional EMA (Exponential Moving Average) updates.
  - Inference helper for the teacher model.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn

from .unet_2p5d import UNet2p5D, build_model


class TeacherStudentWrapper(nn.Module):
    """Holds a teacher and a student model.

    If ``share_architecture`` is True (default) the teacher is a deep copy of
    the student initialised from the same weights.  The teacher is *not*
    updated by gradient descent; instead, its weights are updated via EMA
    after each student optimisation step.

    Args:
        cfg: Project config dict with ``model.*`` and ``teacher.*`` keys.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.student = build_model(cfg)
        tcfg = cfg.get("teacher", {})

        if tcfg.get("use_teacher_student", True):
            if tcfg.get("share_architecture", True):
                self.teacher = copy.deepcopy(self.student)
            else:
                self.teacher = build_model(cfg)
            # Teacher does not require gradients
            for p in self.teacher.parameters():
                p.requires_grad = False
            self.ema_decay = tcfg.get("ema_decay", 0.999)
        else:
            self.teacher = None
            self.ema_decay = 0.0

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Student forward pass."""
        return self.student(x)

    @torch.no_grad()
    def teacher_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Teacher forward pass (no grad)."""
        if self.teacher is None:
            return self.student(x)
        return self.teacher(x)

    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_teacher(self) -> None:
        """EMA update: teacher ← decay * teacher + (1-decay) * student."""
        if self.teacher is None:
            return
        for t_param, s_param in zip(self.teacher.parameters(), self.student.parameters()):
            t_param.data.mul_(self.ema_decay).add_(s_param.data, alpha=1.0 - self.ema_decay)

    def load_teacher_from_checkpoint(self, path: str, map_location: str = "cpu") -> None:
        """Load teacher weights from a saved checkpoint (e.g. supervised model)."""
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        if self.teacher is None:
            self.teacher = copy.deepcopy(self.student)
            for p in self.teacher.parameters():
                p.requires_grad = False
        self.teacher.load_state_dict(state, strict=False)
