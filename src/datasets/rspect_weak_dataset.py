"""
RSPECT weak-supervision dataset: image-level / slice-level PE labels.

When pseudo labels are available they are loaded as the target mask.
Otherwise the target is an empty mask (all zeros).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

from .base_dataset import BaseDataset
from ..utils.io import load_image
from ..utils.preprocess import apply_ct_window, resize_image, resize_mask


class RSPECTWeakDataset(BaseDataset):
    """PyTorch Dataset for RSPECT weak (image-level) supervision."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        split: str = "train",
        image_size: int = 256,
        num_slices: int = 5,
        window_center: float = 250.0,
        window_width: float = 700.0,
        transform=None,
        sample_weight: float = 0.3,
        pseudo_label_dir: Optional[str] = None,
        use_pseudo_labels: bool = False,
        pseudo_threshold: float = 0.5,
        use_soft_pseudo: bool = False,
    ):
        super().__init__(
            image_size=image_size,
            num_slices=num_slices,
            window_center=window_center,
            window_width=window_width,
            transform=transform,
            supervision_type="weak",
            sample_weight=sample_weight,
        )
        self.pseudo_label_dir = pseudo_label_dir
        self.use_pseudo_labels = use_pseudo_labels
        self.pseudo_threshold = pseudo_threshold
        self.use_soft_pseudo = use_soft_pseudo

        df = manifest[
            (manifest["dataset_name"] == "RSPECT") & (manifest["split"] == split)
        ].copy().reset_index(drop=True)

        self._entries: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            self._entries.append({
                "case_id": row["case_id"],
                "slice_id": row["slice_id"],
                "image_path": row["image_path"],
                "pe_present": int(row.get("pe_present", 0)) if pd.notna(row.get("pe_present")) else 0,
            })

        # study -> sorted slice list for 2.5D
        self._study_slices: Dict[str, List[str]] = {}
        if len(df) > 0:
            for study in df["case_id"].unique():
                sub = df[df["case_id"] == study]
                self._study_slices[study] = sorted(sub["image_path"].unique().tolist())

    def __len__(self) -> int:
        return len(self._entries)

    def _load_pseudo_label(self, case_id: str, slice_id: str) -> Optional[np.ndarray]:
        """Try to load a pseudo label .npy file."""
        if not self.use_pseudo_labels or self.pseudo_label_dir is None:
            return None
        pseudo_path = Path(self.pseudo_label_dir) / case_id / f"{slice_id}.npy"
        if pseudo_path.exists():
            pseudo = np.load(str(pseudo_path)).astype(np.float32)
            if not self.use_soft_pseudo:
                pseudo = (pseudo > self.pseudo_threshold).astype(np.float32)
            return pseudo
        return None

    def _load_sample(self, index: int) -> Dict[str, Any]:
        entry = self._entries[index]
        case_id = entry["case_id"]
        img_path = entry["image_path"]
        pe_present = entry["pe_present"]

        # Load central slice
        central = load_image(img_path)
        orig_H, orig_W = central.shape[:2]

        # Build 2.5D
        study_slices = self._study_slices.get(case_id, [img_path])
        try:
            center_pos = study_slices.index(img_path)
        except ValueError:
            center_pos = 0

        half = self.num_slices // 2
        slices_stack = []
        for offset in range(-half, half + 1):
            idx = max(0, min(len(study_slices) - 1, center_pos + offset))
            s = load_image(study_slices[idx])
            s = apply_ct_window(s, self.window_center, self.window_width)
            s = resize_image(s, (self.image_size, self.image_size))
            slices_stack.append(s)
        image = np.stack(slices_stack, axis=0)

        # Load pseudo label or empty mask
        mask = self._load_pseudo_label(case_id, entry["slice_id"])
        if mask is not None:
            mask = resize_mask(mask, (self.image_size, self.image_size))
        else:
            mask = np.zeros((self.image_size, self.image_size), dtype=np.float32)

        return {
            "image": image,
            "mask": mask,
            "box": None,
            "metadata": {
                "case_id": case_id,
                "slice_id": entry["slice_id"],
                "dataset": "RSPECT",
                "pe_present": pe_present,
            },
        }
