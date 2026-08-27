from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from config import SFIRConfig


def compute_sfir_loss(
    outputs: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    cfg: SFIRConfig,
) -> Dict[str, torch.Tensor]:
    """Implement the objectives in equations (14)-(18)."""

    # Eq. (14): overall-score regression.
    loss_reg = F.mse_loss(outputs["overall"], batch["overall_target"])

    # Eq. (15): four-dimensional profile regression.
    loss_dim = F.mse_loss(outputs["dimension_scores"], batch["dimension_target"])

    # Eq. (16): high-identification binary classification.
    loss_cls = F.binary_cross_entropy_with_logits(
        outputs["high_logit"], batch["class_target"]
    )

    # Eq. (17): reliability-weighted semantic-facial consistency.
    detached_reliability = outputs["visual_reliability"].detach()
    loss_con = (
        detached_reliability * outputs["discrepancy"]
    ).sum() / detached_reliability.sum().clamp_min(cfg.eps)

    # Eq. (5): weighted deviation around the dimension-level polarity.
    # Absolute deviation is used to make the textual stability objective
    # non-negative while preserving the manuscript's weighted-centering logic.
    deviation = (
        outputs["polarities"] - outputs["mean_polarity"].unsqueeze(1)
    ).abs()
    loss_stab = (outputs["omega"] * deviation).sum(dim=(1, 2)).mean()

    # Eq. (18): joint training objective.
    total = (
        loss_reg
        + cfg.lambda_dim * loss_dim
        + cfg.lambda_cls * loss_cls
        + cfg.lambda_con * loss_con
        + cfg.lambda_stab * loss_stab
    )

    return {
        "total": total,
        "reg": loss_reg,
        "dim": loss_dim,
        "cls": loss_cls,
        "con": loss_con,
        "stab": loss_stab,
    }
