"""
Base dataset: common 2.5D PE segmentation dataset interface.

All concrete datasets (FUMPE, CAD-PE, RSPECT, …) inherit from this class.

Each ``__getitem__`` returns a dict with at least:
    image          : (C, H, W) float32 tensor     (C = num_input_slices)
    target         : (1, H, W) float32 tensor      (mask / soft target / zeros)
    target_weight  : (1, H, W) float32 tensor      (per-pixel confidence weight)
    supervision    : str                            ("strong" / "box" / "weak")
    sample_weight  : float                          (source-aware scalar)
    metadata       : dict                           (case_id, slice_idx, …)
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class BaseDataset(Dataset, ABC):
    """Abstract base for all PE segmentation datasets."""

    def __init__(
        self,
        image_size: int = 256,
        num_slices: int = 5,
        window_center: float = 250.0,
        window_width: float = 700.0,
        transform=None,
        supervision_type: str = "strong",
        sample_weight: float = 1.0,
    ):
        self.image_size = image_size
        self.num_slices = num_slices
        self.window_center = window_center
        self.window_width = window_width
        self.transform = transform
        self.supervision_type = supervision_type
        self.sample_weight = sample_weight

    # ------------------------------------------------------------------

    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def _load_sample(self, index: int) -> Dict[str, Any]:
        """Return a dict with keys: image (k,H,W), mask (H,W), box, metadata."""
        ...

    # ------------------------------------------------------------------

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self._load_sample(index)

        image = sample["image"]               # (k, H, W) float32 [0,1]
        mask = sample.get("mask")             # (H, W) float32 or None
        box = sample.get("box")               # [x1,y1,x2,y2] or None
        metadata = sample.get("metadata", {})

        H, W = image.shape[1], image.shape[2]

        # --- Target & weight ---
        if mask is not None:
            target = mask.astype(np.float32)
        else:
            target = np.zeros((H, W), dtype=np.float32)

        target_weight = np.ones((H, W), dtype=np.float32)

        # --- Apply augmentation to central slice + mask ---
        if self.transform is not None:
            center = self.num_slices // 2
            # get replay parameters from central slice
            import albumentations as A
            replay_transform = A.ReplayCompose(self.transform.transforms,
                                                additional_targets={"mask": "mask"})
            aug = replay_transform(image=image[center], mask=target)
            replay = aug["replay"]
            target = aug["mask"]

            # replay on all slices
            new_slices = []
            for i in range(image.shape[0]):
                aug_i = A.ReplayCompose.replay(replay, image=image[i])
                new_slices.append(aug_i["image"])
            image = np.stack(new_slices, axis=0)

            # resize target_weight to match
            import cv2
            target_weight = cv2.resize(
                target_weight,
                (image.shape[2], image.shape[1]),
                interpolation=cv2.INTER_NEAREST,
            )

            # rescale box
            if box is not None:
                sy = image.shape[1] / H
                sx = image.shape[2] / W
                box = box.astype(np.float32)
                box[0] *= sx; box[1] *= sy; box[2] *= sx; box[3] *= sy
                box[0] = np.clip(box[0], 0, image.shape[2] - 1)
                box[1] = np.clip(box[1], 0, image.shape[1] - 1)
                box[2] = np.clip(box[2], 0, image.shape[2] - 1)
                box[3] = np.clip(box[3], 0, image.shape[1] - 1)

        # --- To tensors ---
        image_t = torch.from_numpy(image).float()                    # (k, H, W)
        target_t = torch.from_numpy(target).float().unsqueeze(0)     # (1, H, W)
        weight_t = torch.from_numpy(target_weight).float().unsqueeze(0)  # (1, H, W)

        metadata["supervision_type"] = self.supervision_type
        if box is not None:
            metadata["box"] = box.tolist()

        return {
            "image": image_t,
            "target": target_t,
            "target_weight": weight_t,
            "supervision": self.supervision_type,
            "sample_weight": self.sample_weight,
            "metadata": metadata,
        }
