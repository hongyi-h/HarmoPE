"""
Pseudo-label generation: run teacher model on unlabelled / weakly-labelled
slices and save pseudo masks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..utils.io import save_numpy


@torch.no_grad()
def generate_pseudo_labels(
    model: torch.nn.Module,
    dataloader: DataLoader,
    output_dir: str,
    threshold: float = 0.5,
    use_soft: bool = False,
    negative_as_bg: bool = True,
    connected_component_filter: bool = True,
    min_component_size: int = 10,
    device: str = "cuda",
) -> int:
    """Generate pseudo labels using a trained (teacher) model.

    For each sample returned by the dataloader, runs inference and saves
    the pseudo mask to ``output_dir/<case_id>/<slice_id>.npy``.

    Args:
        model: Trained model (teacher).
        dataloader: DataLoader yielding weak/unlabelled samples.
        output_dir: Root directory for pseudo label outputs.
        threshold: Probability threshold for hard pseudo labels.
        use_soft: If True, save raw probabilities rather than binarised masks.
        negative_as_bg: If True, PE-negative slices get all-zero pseudo labels.
        connected_component_filter: If True, keep only the largest connected
            component(s) above ``min_component_size``.
        min_component_size: Minimum component size to retain.
        device: Compute device.

    Returns:
        Number of pseudo labels saved.
    """
    model.eval()
    model.to(device)
    out_root = Path(output_dir)
    count = 0

    for batch in tqdm(dataloader, desc="Generating pseudo labels"):
        images = batch["image"].to(device)
        metadata_list = batch["metadata"]

        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()  # (B, 1, H, W)

        for i in range(probs.shape[0]):
            meta = metadata_list[i]
            case_id = str(meta.get("case_id", "unknown"))
            slice_id = str(meta.get("slice_id", meta.get("slice_idx", i)))
            pe_present = meta.get("pe_present", 1)

            prob_map = probs[i, 0]  # (H, W)

            # For known negative slices, set pseudo label to background
            if negative_as_bg and pe_present == 0:
                pseudo = np.zeros_like(prob_map)
            else:
                if use_soft:
                    pseudo = prob_map
                else:
                    pseudo = (prob_map > threshold).astype(np.float32)

                    # Connected component filtering
                    if connected_component_filter and pseudo.sum() > 0:
                        pseudo = _filter_components(pseudo, min_component_size)

            save_path = str(out_root / case_id / f"{slice_id}.npy")
            save_numpy(save_path, pseudo)
            count += 1

    return count


def _filter_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Keep only connected components with area >= min_size."""
    from scipy import ndimage

    labelled, num_features = ndimage.label(mask)
    if num_features == 0:
        return mask

    filtered = np.zeros_like(mask)
    for comp_id in range(1, num_features + 1):
        component = (labelled == comp_id)
        if component.sum() >= min_size:
            filtered[component] = 1.0

    return filtered
