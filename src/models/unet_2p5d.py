"""
2.5D UNet model using segmentation_models_pytorch.

Input:  (B, num_slices, H, W)  — e.g. 5 adjacent CT slices.
Output: (B, 1, H, W)           — single-channel PE probability map.

The encoder (e.g. ResNet34) is adapted to accept *num_slices* input channels
instead of the usual 3 RGB channels.  If ImageNet pretrained weights are used,
the first conv layer weights are averaged / replicated to match the new channel
count.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class UNet2p5D(nn.Module):
    """Lightweight 2.5D UNet for PE segmentation.

    Args:
        encoder_name: timm/smp encoder name (default ``"resnet34"``).
        encoder_weights: Pretrained weights (``"imagenet"`` or ``None``).
        in_channels: Number of input slices (default 5).
        classes: Number of output classes (default 1).
        dropout: Decoder dropout rate.
    """

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 5,
        classes: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            decoder_use_batchnorm=True,
            decoder_attention_type=None,
        )
        # Optional dropout before segmentation head
        if dropout > 0:
            self.drop = nn.Dropout2d(p=dropout)
        else:
            self.drop = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, C, H, W) where C = num_input_slices.

        Returns:
            (B, 1, H, W) raw logits (apply sigmoid externally).
        """
        features = self.model.encoder(x)
        decoder_out = self.model.decoder(*features)
        decoder_out = self.drop(decoder_out)
        logits = self.model.segmentation_head(decoder_out)
        return logits

    def freeze_encoder(self) -> None:
        """Freeze encoder parameters (useful for fine-tuning decoder only)."""
        for param in self.model.encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze encoder parameters."""
        for param in self.model.encoder.parameters():
            param.requires_grad = True


def build_model(cfg: dict) -> UNet2p5D:
    """Construct a UNet2p5D from a config dict.

    Args:
        cfg: Project config with ``model.*`` keys.

    Returns:
        UNet2p5D instance.
    """
    mcfg = cfg.get("model", {})
    model = UNet2p5D(
        encoder_name=mcfg.get("encoder_name", "resnet34"),
        encoder_weights=mcfg.get("encoder_weights", "imagenet"),
        in_channels=mcfg.get("in_channels", cfg.get("num_input_slices", 5)),
        classes=mcfg.get("classes", 1),
        dropout=mcfg.get("dropout", 0.2),
    )
    if mcfg.get("freeze_encoder", False):
        model.freeze_encoder()
    return model
