"""
CAD-PE dataset: pixel-level supervised PE segmentation using NRRD volumes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .base_dataset import BaseDataset
from ..utils.io import load_image
from ..utils.preprocess import apply_ct_window, build_2p5d_input, resize_mask


class CADPEDataset(BaseDataset):
    """PyTorch Dataset for CAD-PE pixel-level PE segmentation.

    CAD-PE stores full 3-D NRRD volumes.  The manifest has one row per volume
    (``slice_id == -1``).  At ``__init__`` time we expand each volume into
    individual slice entries so ``__len__`` returns the total number of slices.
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
            (manifest["dataset_name"] == "CAD-PE") & (manifest["split"] == split)
        ].copy().reset_index(drop=True)

        # Expand volumes to slice-level entries
        self._cache: Dict[str, tuple] = {}
        self._entries: List[Dict[str, Any]] = []

        for _, row in df.iterrows():
            case_id = row["case_id"]
            vol, mask_vol = self._load_volume(row)
            D = vol.shape[0]
            for s in range(D):
                self._entries.append({
                    "case_id": case_id,
                    "slice_idx": s,
                    "image_path": row["image_path"],
                    "mask_path": row["mask_path"],
                })

    def _load_volume(self, row: pd.Series) -> tuple:
        case_id = row["case_id"]
        if case_id in self._cache:
            return self._cache[case_id]

        vol = load_image(row["image_path"])  # (D, H, W) or (H, W, D)
        # NRRD volumes can be (X, Y, Z) → ensure (D, H, W) where D is the
        # axial (z) axis.  Heuristic: if last dim is smallest, transpose.
        if vol.ndim == 3 and vol.shape[2] < vol.shape[0] and vol.shape[2] < vol.shape[1]:
            vol = vol.transpose(2, 0, 1)

        mask_path = row["mask_path"]
        if mask_path and Path(mask_path).exists():
            mask_vol = load_image(mask_path)
            if mask_vol.ndim == 3 and mask_vol.shape[2] < mask_vol.shape[0]:
                mask_vol = mask_vol.transpose(2, 0, 1)
            mask_vol = (mask_vol > 0).astype(np.float32)
        else:
            mask_vol = np.zeros_like(vol, dtype=np.float32)

        # Ensure they have the same depth
        D = min(vol.shape[0], mask_vol.shape[0])
        vol = vol[:D]
        mask_vol = mask_vol[:D]

        self._cache[case_id] = (vol, mask_vol)
        return vol, mask_vol

    def __len__(self) -> int:
        return len(self._entries)

    def _load_sample(self, index: int) -> Dict[str, Any]:
        entry = self._entries[index]
        case_id = entry["case_id"]
        slice_idx = entry["slice_idx"]

        vol, mask_vol = self._cache[case_id]

        image = build_2p5d_input(
            vol, slice_idx,
            num_slices=self.num_slices,
            image_size=(self.image_size, self.image_size),
            window_center=self.window_center,
            window_width=self.window_width,
        )

        mask = mask_vol[slice_idx]
        mask = resize_mask(mask, (self.image_size, self.image_size))

        return {
            "image": image,
            "mask": mask,
            "box": None,
            "metadata": {
                "case_id": case_id,
                "slice_idx": slice_idx,
                "dataset": "CAD-PE",
            },
        }
