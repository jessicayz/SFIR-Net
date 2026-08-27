from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class SFIRConfig:
    """Configuration aligned with the SFIR-Net manuscript."""

    num_dimensions: int = 4
    scale_dim: int = 32
    question_dim: int = 64
    text_dim: int = 128
    face_dim: int = 128
    background_dim: int = 16
    semantic_dim: int = 128
    common_dim: int = 64
    fusion_dim: int = 128
    dropout: float = 0.30
    semantic_temperature: float = 0.08
    discrepancy_tolerance: float = 0.35
    eps: float = 1e-8

    # Loss weights. The manuscript reports lambda_dim=1.00, lambda_con=0.40,
    # and lambda_stab=0.10. It does not separately report lambda_cls, so the
    # implementation keeps the classification loss at unit weight by default.
    lambda_dim: float = 1.00
    lambda_cls: float = 1.00
    lambda_con: float = 0.40
    lambda_stab: float = 0.10

    # Training defaults reported in the manuscript.
    batch_size: int = 16
    epochs: int = 80
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    num_workers: int = 0
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
