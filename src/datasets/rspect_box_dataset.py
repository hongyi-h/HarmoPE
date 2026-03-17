"""
Augmented RSPECT dataset: box-level supervised PE segmentation.

Each sample is a single DICOM slice with one or more bounding boxes.
Multiple boxes per slice are combined into a single box-derived target.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd

from .base_dataset import BaseDataset
from ..utils.io import load_image
from ..utils.preprocess import apply_ct_window, resize_image


class RSPECTBoxDataset(BaseDataset):
    """PyTorch Dataset for Augmented RSPECT box-level supervision."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        split: str = "train",
        image_size: int = 256,
        num_slices: int = 5,
        window_center: float = 250.0,
        window_width: float = 700.0,
        transform=None,
        sample_weight: float = 0.6,
        box_mode: str = "soft",
        center_ratio: float = 0.6,
        boundary_value: float = 0.5,
    ):
        super().__init__(
            image_size=image_size,
            num_slices=num_slices,
            window_center=window_center,
            window_width=window_width,
            transform=transform,
            supervision_type="box",
            sample_weight=sample_weight,
        )
        self.box_mode = box_mode
        self.center_ratio = center_ratio
        self.boundary_value = boundary_value

        df = manifest[
            (manifest["dataset_name"] == "AugRSPECT") & (manifest["split"] == split)
        ].copy().reset_index(drop=True)

        # Group by (case_id, slice_id) and aggregate boxes
        self._entries: List[Dict[str, Any]] = []
        if len(df) > 0:
            grouped = df.groupby(["case_id", "slice_id"])
            for (case_id, slice_id), group in grouped:
                boxes = []
                for _, r in group.iterrows():
                    try:
                        x1, y1, x2, y2 = float(r["box_x1"]), float(r["box_y1"]), float(r["box_x2"]), float(r["box_y2"])
                        boxes.append([x1, y1, x2, y2])
                    except (ValueError, TypeError):
                        continue
                if boxes:
                    self._entries.append({
                        "case_id": case_id,
                        "slice_id": slice_id,
                        "image_path": group.iloc[0]["image_path"],
                        "boxes": np.array(boxes, dtype=np.float32),
                    })

        # Build study -> series -> sorted slice list for 2.5D context
        self._study_slices: Dict[str, List[str]] = {}
        if len(df) > 0:
            for study in df["case_id"].unique():
                sub = df[df["case_id"] == study]
                paths = sub["image_path"].unique().tolist()
                self._study_slices[study] = sorted(paths)

    def __len__(self) -> int:
        return len(self._entries)

    def _load_sample(self, index: int) -> Dict[str, Any]:
        entry = self._entries[index]
        case_id = entry["case_id"]
        img_path = entry["image_path"]
        boxes = entry["boxes"]

        # Load central slice
        central = load_image(img_path)  # (H, W) HU values
        orig_H, orig_W = central.shape[:2]

        # Build 2.5D: get neighbouring slices from the same study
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
        image = np.stack(slices_stack, axis=0)  # (k, H, W)

        # Scale boxes to resized coords
        sy = self.image_size / orig_H
        sx = self.image_size / orig_W
        scaled_boxes = boxes.copy()
        scaled_boxes[:, [0, 2]] *= sx
        scaled_boxes[:, [1, 3]] *= sy
        scaled_boxes[:, [0, 2]] = np.clip(scaled_boxes[:, [0, 2]], 0, self.image_size - 1)
        scaled_boxes[:, [1, 3]] = np.clip(scaled_boxes[:, [1, 3]], 0, self.image_size - 1)

        # Generate box-derived mask target
        from ..training.box_supervision import boxes_to_target
        mask = boxes_to_target(
            scaled_boxes, self.image_size, self.image_size,
            mode=self.box_mode,
            center_ratio=self.center_ratio,
            boundary_value=self.boundary_value,
        )

        # Return the first box as primary for metadata
        primary_box = scaled_boxes[0]

        return {
            "image": image,
            "mask": mask,
            "box": primary_box,
            "metadata": {
                "case_id": case_id,
                "slice_id": entry["slice_id"],
                "dataset": "AugRSPECT",
                "num_boxes": len(scaled_boxes),
            },
        }
