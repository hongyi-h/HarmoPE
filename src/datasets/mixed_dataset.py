"""
Mixed dataset & dataloader builder: combines strong / box / weak datasets
with configurable sampling ratios.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

from .fumpe_dataset import FUMPEDataset
from .cadpe_dataset import CADPEDataset
from .rspect_box_dataset import RSPECTBoxDataset
from .rspect_weak_dataset import RSPECTWeakDataset
from .transforms import get_train_transforms, get_val_transforms


def build_datasets(
    manifest: pd.DataFrame,
    cfg: dict,
    split: str = "train",
) -> List[Dataset]:
    """Instantiate enabled dataset objects for a given split.

    Args:
        manifest: Combined manifest DataFrame.
        cfg: Project config dict.
        split: "train" or "val".

    Returns:
        List of Dataset instances.
    """
    datasets: List[Dataset] = []
    sup = cfg.get("supervision", {})
    method = cfg.get("method", {})
    box_cfg = cfg.get("box_supervision", {})
    pseudo_cfg = cfg.get("pseudo_label", {})
    loss_cfg = cfg.get("loss", {})
    dcfg = cfg.get("data", {})

    img_size = cfg.get("image_size", 256)
    num_slices = cfg.get("num_input_slices", 5)
    wc = cfg.get("ct_window_center", 250)
    ww = cfg.get("ct_window_width", 700)

    tfm = get_train_transforms(img_size) if split == "train" else get_val_transforms(img_size)

    # Strong: FUMPE
    if sup.get("use_fumpe", True):
        ds = FUMPEDataset(
            manifest, split=split,
            image_size=img_size, num_slices=num_slices,
            window_center=wc, window_width=ww,
            transform=tfm,
            sample_weight=loss_cfg.get("strong_weight", 1.0),
        )
        if len(ds) > 0:
            datasets.append(ds)

    # Strong: CAD-PE
    if sup.get("use_cadpe", True):
        ds = CADPEDataset(
            manifest, split=split,
            image_size=img_size, num_slices=num_slices,
            window_center=wc, window_width=ww,
            transform=tfm,
            sample_weight=loss_cfg.get("strong_weight", 1.0),
        )
        if len(ds) > 0:
            datasets.append(ds)

    # Box: Augmented RSPECT
    if sup.get("use_aug_rspect", True) and method.get("use_box_supervision", True):
        ds = RSPECTBoxDataset(
            manifest, split=split,
            image_size=img_size, num_slices=num_slices,
            window_center=wc, window_width=ww,
            transform=tfm,
            sample_weight=loss_cfg.get("box_weight", 0.6),
            box_mode=box_cfg.get("mode", "soft"),
            center_ratio=box_cfg.get("center_ratio", 0.6),
            boundary_value=box_cfg.get("boundary_value", 0.5),
        )
        if len(ds) > 0:
            datasets.append(ds)

    # Weak: RSPECT
    if sup.get("use_rspect_weak", True):
        ds = RSPECTWeakDataset(
            manifest, split=split,
            image_size=img_size, num_slices=num_slices,
            window_center=wc, window_width=ww,
            transform=tfm,
            sample_weight=loss_cfg.get("weak_weight", 0.3),
            pseudo_label_dir=dcfg.get("pseudo_label_dir", "pseudo_labels"),
            use_pseudo_labels=method.get("use_pseudo_labels", False),
            pseudo_threshold=pseudo_cfg.get("threshold", 0.5),
            use_soft_pseudo=pseudo_cfg.get("use_soft", False),
        )
        if len(ds) > 0:
            datasets.append(ds)

    return datasets


def build_mixed_dataloader(
    manifest: pd.DataFrame,
    cfg: dict,
    split: str = "train",
) -> DataLoader:
    """Build a DataLoader that combines all enabled datasets.

    For training, a WeightedRandomSampler is used to respect the configured
    sampling ratios (strong / box / weak).  For validation, samples are iterated
    sequentially.

    Args:
        manifest: Combined manifest DataFrame.
        cfg: Project config.
        split: "train" or "val".

    Returns:
        PyTorch DataLoader.
    """
    datasets = build_datasets(manifest, cfg, split)
    if not datasets:
        raise ValueError(f"No datasets available for split='{split}'")

    combined = ConcatDataset(datasets)
    tcfg = cfg.get("training", {})
    batch_size = tcfg.get("batch_size", 8)
    num_workers = tcfg.get("num_workers", 2)
    pin_memory = tcfg.get("pin_memory", True)

    if split == "train":
        # Build per-sample weights for WeightedRandomSampler
        samp_cfg = cfg.get("sampling", {})
        ratio_map = {
            "strong": samp_cfg.get("strong_ratio", 0.4),
            "box": samp_cfg.get("box_ratio", 0.3),
            "weak": samp_cfg.get("weak_ratio", 0.3),
        }
        # Count samples per supervision type
        type_counts: Dict[str, int] = {}
        sample_types: List[str] = []
        offset = 0
        for ds in datasets:
            for i in range(len(ds)):
                stype = ds.supervision_type
                sample_types.append(stype)
                type_counts[stype] = type_counts.get(stype, 0) + 1

        # Compute per-sample weight
        weights = []
        for stype in sample_types:
            type_ratio = ratio_map.get(stype, 0.3)
            type_count = type_counts.get(stype, 1)
            w = type_ratio / type_count
            weights.append(w)

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(combined),
            replacement=True,
        )
        return DataLoader(
            combined, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
            collate_fn=pe_collate_fn,
        )
    else:
        return DataLoader(
            combined, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
            collate_fn=pe_collate_fn,
        )


def pe_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function that handles mixed supervision types.

    Returns a dict of batched tensors plus lists of metadata.
    """
    images = torch.stack([b["image"] for b in batch])
    targets = torch.stack([b["target"] for b in batch])
    weights = torch.stack([b["target_weight"] for b in batch])
    sample_weights = torch.tensor([b["sample_weight"] for b in batch], dtype=torch.float32)
    supervisions = [b["supervision"] for b in batch]
    metadata = [b["metadata"] for b in batch]

    return {
        "image": images,
        "target": targets,
        "target_weight": weights,
        "sample_weight": sample_weights,
        "supervision": supervisions,
        "metadata": metadata,
    }
