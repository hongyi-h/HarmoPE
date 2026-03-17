"""
FUMPE dataset: pixel-level supervised PE segmentation.

FUMPE provides 35 cases with DICOM CT slices and .mat ground-truth masks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from .base_dataset import BaseDataset
from ..utils.io import load_image, load_dicom_series
from ..utils.preprocess import apply_ct_window, build_2p5d_input, resize_image, resize_mask


class FUMPEDataset(BaseDataset):
    """PyTorch Dataset for FUMPE pixel-level PE segmentation.

    The manifest should contain one row per DICOM slice with columns
    ``image_path``, ``mask_path``, ``case_id``, ``slice_id``, ``split``.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        split: str = "train",
        image_size: int = 256,
        num_slices: int = 5,
        window_center: float = 250.0,
        window_width: float = 700.0,
        transform=None,
        sample_weight: float = 1.0,
    ):
        super().__init__(
            image_size=image_size,
            num_slices=num_slices,
            window_center=window_center,
            window_width=window_width,
            transform=transform,
            supervision_type="strong",
            sample_weight=sample_weight,
        )
        df = manifest[
            (manifest["dataset_name"] == "FUMPE") & (manifest["split"] == split)
        ].copy()
        self.samples = df.reset_index(drop=True)

        # Cache: case_id -> (volume, mask_volume)
        self._cache: Dict[str, tuple] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _get_volume(self, case_id: str, row: pd.Series) -> tuple:
        """Load and cache the 3-D volume + mask for a case."""
        if case_id in self._cache:
            return self._cache[case_id]

        # --- Load DICOM volume ---
        dcm_path = Path(row["image_path"])
        dcm_dir = dcm_path.parent
        volume, _ = load_dicom_series(str(dcm_dir))

        # --- Load .mat mask ---
        mask_path = row["mask_path"]
        if mask_path and Path(mask_path).exists():
            mask_vol = load_image(mask_path)  # io.load_image handles .mat
            # Ensure mask_vol has same D as volume
            if mask_vol.ndim == 3:
                # .mat masks may be (H, W, D) -> transpose to (D, H, W)
                if mask_vol.shape[2] == volume.shape[0]:
                    mask_vol = mask_vol.transpose(2, 0, 1)
                elif mask_vol.shape[0] != volume.shape[0]:
                    # Try other arrangements
                    if mask_vol.shape[1] == volume.shape[0]:
                        mask_vol = mask_vol.transpose(1, 0, 2)
            mask_vol = (mask_vol > 0).astype(np.float32)
        else:
            mask_vol = np.zeros_like(volume)

        self._cache[case_id] = (volume, mask_vol)
        return volume, mask_vol

    def _load_sample(self, index: int) -> Dict[str, Any]:
        row = self.samples.iloc[index]
        case_id = row["case_id"]
        slice_idx = int(row["slice_id"])

        volume, mask_vol = self._get_volume(case_id, row)

        # Build 2.5D input
        image = build_2p5d_input(
            volume, slice_idx,
            num_slices=self.num_slices,
            image_size=(self.image_size, self.image_size),
            window_center=self.window_center,
            window_width=self.window_width,
        )  # (k, H, W)

        # Get corresponding mask slice
        if mask_vol.shape[0] > slice_idx:
            mask = mask_vol[slice_idx]
        else:
            mask = np.zeros((volume.shape[1], volume.shape[2]), dtype=np.float32)
        mask = resize_mask(mask, (self.image_size, self.image_size))

        return {
            "image": image,
            "mask": mask,
            "box": None,
            "metadata": {
                "case_id": case_id,
                "slice_idx": slice_idx,
                "dataset": "FUMPE",
            },
        }
