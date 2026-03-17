"""
Custom collate function for mixed-supervision PE batches.

Re-exported from mixed_dataset for convenience.
"""

from .mixed_dataset import pe_collate_fn

__all__ = ["pe_collate_fn"]
