from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ScaleEncoder(nn.Module):
    """Encode one normalized scale value per identity dimension into q_j."""

    def __init__(self, output_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(1, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )

    def forward(self, scale_values: torch.Tensor) -> torch.Tensor:
        return self.encoder(scale_values.unsqueeze(-1))


class BackgroundEncoder(nn.Module):
    """Project numeric language-background metadata into the model representation M."""

    def __init__(self, input_dim: int, output_dim: int = 16, dropout: float = 0.30):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(output_dim),
        )

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        return self.encoder(metadata)


class ChineseRobertaEncoder(nn.Module):
    """Optional Chinese RoBERTa encoder used for text/question representations.

    The dependency is imported lazily so the SFIR core can run on precomputed
    features without requiring Transformers or network access.
    """

    def __init__(
        self,
        model_name: str = "hfl/chinese-roberta-wwm-ext",
        output_dim: int = 128,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError(
                "ChineseRobertaEncoder requires `transformers`. Install it before use."
            ) from exc
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = int(self.backbone.config.hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, output_dim), nn.GELU(), nn.LayerNorm(output_dim)
        )
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.proj(pooled)


class ResNet18TemporalEncoder(nn.Module):
    """ResNet-18 frame encoder followed by a two-layer temporal Transformer."""

    def __init__(
        self,
        output_dim: int = 128,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        dropout: float = 0.30,
        pretrained: bool = False,
    ):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.frame_encoder = nn.Sequential(*list(backbone.children())[:-1])
        self.frame_proj = nn.Sequential(
            nn.Linear(backbone.fc.in_features, output_dim),
            nn.GELU(),
            nn.LayerNorm(output_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=transformer_heads,
            dim_feedforward=output_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(layer, num_layers=transformer_layers)

    def forward(
        self,
        frames: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # frames: [B, T, 3, H, W]
        batch_size, time_steps = frames.shape[:2]
        flat = frames.flatten(0, 1)
        features = self.frame_encoder(flat).flatten(1)
        features = self.frame_proj(features).view(batch_size, time_steps, -1)
        key_padding_mask = None if valid_mask is None else ~valid_mask.bool()
        return self.temporal_encoder(features, src_key_padding_mask=key_padding_mask)
