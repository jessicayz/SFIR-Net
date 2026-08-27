from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Any

import torch
from torch.utils.data import Dataset


REQUIRED_KEYS = {
    "sample_id",
    "q",
    "g",
    "e",
    "h",
    "m",
    "overall_target",
    "dimension_target",
    "class_target",
}


class SFIRFeatureDataset(Dataset):
    """Student-level feature dataset for SFIR-Net.

    Each item stores representations corresponding to the manuscript notation:
    q: [J, Dq] scale encodings
    g: [J, Dg] question-context encodings
    e: [I, De] text-segment semantic vectors
    h: [T, Dh] facial temporal segment representations
    m: [Dm] language-background representation
    """

    def __init__(self, samples: Sequence[Dict[str, Any]]):
        self.samples = list(samples)
        if not self.samples:
            raise ValueError("Dataset is empty.")
        seen_ids = set()
        for idx, sample in enumerate(self.samples):
            missing = REQUIRED_KEYS.difference(sample)
            if missing:
                raise KeyError(f"Sample {idx} is missing keys: {sorted(missing)}")
            sample_id = str(sample["sample_id"])
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample_id detected: {sample_id}")
            seen_ids.add(sample_id)
            for key in ("q", "g", "e", "h", "m", "dimension_target"):
                tensor = torch.as_tensor(sample[key])
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"Sample {sample_id} contains non-finite values in {key}.")
            if torch.as_tensor(sample["e"]).shape[0] < 1:
                raise ValueError(f"Sample {sample_id} must contain at least one text segment.")
            if torch.as_tensor(sample["h"]).shape[0] < 1:
                raise ValueError(f"Sample {sample_id} must contain at least one facial segment.")
            if not 0.0 <= float(sample["overall_target"]) <= 1.0:
                raise ValueError(f"Sample {sample_id} has overall_target outside [0, 1].")
            if float(sample["class_target"]) not in (0.0, 1.0):
                raise ValueError(f"Sample {sample_id} has a non-binary class_target.")

    @classmethod
    def from_pt(cls, path: str | Path) -> "SFIRFeatureDataset":
        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict) and "samples" in payload:
            payload = payload["samples"]
        if not isinstance(payload, (list, tuple)):
            raise TypeError("Expected a list/tuple of samples or {'samples': ...}.")
        return cls(payload)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.samples[index]


def _pad_sequence_2d(sequences: List[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad [L, D] tensors and return padded data plus a boolean valid mask."""
    if any(x.ndim != 2 for x in sequences):
        raise ValueError("Variable-length sequences must have shape [L, D].")
    feature_dims = {int(x.shape[-1]) for x in sequences}
    if len(feature_dims) != 1:
        raise ValueError("All sequences in a batch must share the same feature dimension.")
    max_len = max(x.shape[0] for x in sequences)
    feature_dim = sequences[0].shape[-1]
    dtype = sequences[0].dtype
    padded = torch.zeros(len(sequences), max_len, feature_dim, dtype=dtype)
    mask = torch.zeros(len(sequences), max_len, dtype=torch.bool)
    for row, tensor in enumerate(sequences):
        length = tensor.shape[0]
        padded[row, :length] = tensor
        mask[row, :length] = True
    return padded, mask


def collate_sfir(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-length text and facial sequences without cross-sample leakage."""
    q = torch.stack([torch.as_tensor(x["q"], dtype=torch.float32) for x in batch])
    g = torch.stack([torch.as_tensor(x["g"], dtype=torch.float32) for x in batch])
    m = torch.stack([torch.as_tensor(x["m"], dtype=torch.float32) for x in batch])

    text_sequences = [torch.as_tensor(x["e"], dtype=torch.float32) for x in batch]
    face_sequences = [torch.as_tensor(x["h"], dtype=torch.float32) for x in batch]
    e, text_mask = _pad_sequence_2d(text_sequences)
    h, face_mask = _pad_sequence_2d(face_sequences)

    return {
        "sample_id": [str(x["sample_id"]) for x in batch],
        "q": q,
        "g": g,
        "e": e,
        "h": h,
        "m": m,
        "text_mask": text_mask,
        "face_mask": face_mask,
        "overall_target": torch.as_tensor(
            [x["overall_target"] for x in batch], dtype=torch.float32
        ),
        "dimension_target": torch.stack(
            [torch.as_tensor(x["dimension_target"], dtype=torch.float32) for x in batch]
        ),
        "class_target": torch.as_tensor(
            [x["class_target"] for x in batch], dtype=torch.float32
        ),
    }
