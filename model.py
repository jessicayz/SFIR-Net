from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import SFIRConfig


def l2_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / x.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)


class SFIRNet(nn.Module):
    """Feature-level implementation of SFIR-Net equations (1)-(13)."""

    def __init__(self, cfg: SFIRConfig):
        super().__init__()
        self.cfg = cfg
        j = cfg.num_dimensions

        # Eq. (1): dimension anchors.
        self.w_q = nn.Linear(cfg.scale_dim, cfg.semantic_dim, bias=False)
        self.w_g = nn.Linear(cfg.question_dim, cfg.semantic_dim, bias=False)
        self.anchor_bias = nn.Parameter(torch.zeros(cfg.semantic_dim))

        # Eq. (2)-(4): semantic attribution and reliability.
        self.text_to_anchor = nn.Linear(cfg.text_dim, cfg.semantic_dim, bias=False)
        self.segment_reliability = nn.Linear(cfg.text_dim, 1)
        self.affective_encoder = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.semantic_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.LayerNorm(cfg.semantic_dim),
        )
        self.polarity_heads = nn.ModuleList(
            [nn.Linear(cfg.semantic_dim, 1) for _ in range(j)]
        )

        # Eq. (6): bilinear temporal relevance.
        self.w_gv = nn.Parameter(torch.empty(cfg.face_dim, cfg.question_dim))
        self.w_sv = nn.Parameter(torch.empty(cfg.face_dim, cfg.semantic_dim))
        nn.init.xavier_uniform_(self.w_gv)
        nn.init.xavier_uniform_(self.w_sv)

        # Eq. (8)-(10): common-space alignment and visual reliability.
        self.p_s = nn.Linear(cfg.semantic_dim, cfg.common_dim, bias=False)
        self.p_f = nn.Linear(cfg.face_dim, cfg.common_dim, bias=False)
        self.p_m = nn.Linear(cfg.background_dim, cfg.common_dim, bias=False)
        self.visual_reliability = nn.Linear(cfg.common_dim * 4, 1)

        # Eq. (11): dimension reliability weighting.
        self.rho_predictor = nn.Linear(3, 1, bias=False)

        # Eq. (12): dimension-specific mappings.
        fusion_input_dim = cfg.semantic_dim + cfg.semantic_dim + cfg.face_dim
        self.dimension_mappings = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(fusion_input_dim, cfg.fusion_dim),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.LayerNorm(cfg.fusion_dim),
                )
                for _ in range(j)
            ]
        )

        # Eq. (13): three prediction heads.
        self.overall_head = nn.Linear(cfg.fusion_dim, 1)
        self.dimension_heads = nn.ModuleList(
            [nn.Linear(cfg.fusion_dim, 1) for _ in range(j)]
        )
        self.high_identification_head = nn.Linear(cfg.fusion_dim, 1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        q = batch["q"]
        g = batch["g"]
        e = batch["e"]
        h = batch["h"]
        m = batch["m"]
        text_mask = batch["text_mask"].bool()
        face_mask = batch["face_mask"].bool()

        if q.ndim != 3 or q.shape[1] != cfg.num_dimensions or q.shape[2] != cfg.scale_dim:
            raise ValueError(f"q must have shape [B, {cfg.num_dimensions}, {cfg.scale_dim}].")
        if g.ndim != 3 or g.shape[1] != cfg.num_dimensions or g.shape[2] != cfg.question_dim:
            raise ValueError(f"g must have shape [B, {cfg.num_dimensions}, {cfg.question_dim}].")
        if e.ndim != 3 or e.shape[2] != cfg.text_dim:
            raise ValueError(f"e must have shape [B, I, {cfg.text_dim}].")
        if h.ndim != 3 or h.shape[2] != cfg.face_dim:
            raise ValueError(f"h must have shape [B, T, {cfg.face_dim}].")
        if m.ndim != 2 or m.shape[1] != cfg.background_dim:
            raise ValueError(f"m must have shape [B, {cfg.background_dim}].")
        if text_mask.shape != e.shape[:2] or face_mask.shape != h.shape[:2]:
            raise ValueError("Sequence masks must match the first two dimensions of e and h.")

        # Eq. (1): A_j = Norm(W_q q_j + W_g g_j + b_a).
        anchors = l2_normalize(self.w_q(q) + self.w_g(g) + self.anchor_bias, cfg.eps)

        # Eq. (2): soft assignment of text segments over dimensions.
        e_anchor = l2_normalize(self.text_to_anchor(e), cfg.eps)
        scores = torch.einsum("bis,bjs->bij", e_anchor, anchors) / cfg.semantic_temperature
        assignment = torch.softmax(scores, dim=-1)
        assignment = assignment * text_mask.unsqueeze(-1).to(assignment.dtype)

        # Eq. (3): segment reliability and normalized evidence weights.
        segment_reliability = torch.sigmoid(self.segment_reliability(e)).squeeze(-1)
        segment_reliability = segment_reliability * text_mask.to(segment_reliability.dtype)
        weighted_assignment = assignment * segment_reliability.unsqueeze(-1)
        omega = weighted_assignment / weighted_assignment.sum(dim=1, keepdim=True).clamp_min(cfg.eps)

        # Eq. (4): dimension-level semantic evidence.
        r = self.affective_encoder(e)
        semantic_evidence = torch.einsum("bij,bis->bjs", omega, r)

        # Eq. (5): per-dimension segment polarities used by the stability loss.
        polarities = []
        for dim_idx, head in enumerate(self.polarity_heads):
            value = head(r).squeeze(-1)
            polarities.append(value)
        polarities = torch.stack(polarities, dim=-1)  # [B, I, J]
        mean_polarity = torch.einsum("bij,bij->bj", omega, polarities)

        # Eq. (6): context-aware temporal selection.
        g_term = torch.einsum("btd,dk,bjk->btj", h, self.w_gv, g)
        s_term = torch.einsum("btd,dk,bjk->btj", h, self.w_sv, semantic_evidence)
        temporal_scores = g_term + s_term
        temporal_scores = temporal_scores.masked_fill(~face_mask.unsqueeze(-1), -1e4)
        alpha = torch.softmax(temporal_scores, dim=1)
        alpha = alpha * face_mask.unsqueeze(-1).to(alpha.dtype)
        alpha = alpha / alpha.sum(dim=1, keepdim=True).clamp_min(cfg.eps)

        # Eq. (7): raw facial evidence.
        facial_raw = torch.einsum("btj,btd->bjd", alpha, h)

        # Eq. (8): aligned common-space representations.
        s_aligned = l2_normalize(self.p_s(semantic_evidence), cfg.eps)
        f_aligned = l2_normalize(self.p_f(facial_raw), cfg.eps)
        m_aligned = l2_normalize(self.p_m(m), cfg.eps)
        m_expanded = m_aligned.unsqueeze(1).expand(-1, cfg.num_dimensions, -1)

        # Eq. (9): semantic-facial discrepancy and visual reliability.
        discrepancy = (s_aligned - f_aligned).abs().mean(dim=-1)
        reliability_input = torch.cat(
            [s_aligned, f_aligned, (s_aligned - f_aligned).abs(), m_expanded], dim=-1
        )
        visual_reliability = torch.sigmoid(self.visual_reliability(reliability_input)).squeeze(-1)

        # Eq. (10): continuous retention and calibrated facial evidence.
        retention = torch.exp(-F.relu(discrepancy - cfg.discrepancy_tolerance))
        facial_calibrated = facial_raw * (
            retention * visual_reliability
        ).unsqueeze(-1)

        # Eq. (11): semantic reliability summary and dimension fusion weights.
        semantic_reliability = (
            (assignment * segment_reliability.unsqueeze(-1)).sum(dim=1)
            / assignment.sum(dim=1).clamp_min(cfg.eps)
        )
        reliability_vector = torch.stack(
            [semantic_reliability, visual_reliability, retention], dim=-1
        )
        rho_logits = self.rho_predictor(reliability_vector).squeeze(-1)
        rho = torch.softmax(rho_logits, dim=-1)

        # Eq. (12): dimension-specific representations and student-level identity vector.
        dimension_vectors = []
        for dim_idx, mapper in enumerate(self.dimension_mappings):
            fused = torch.cat(
                [
                    anchors[:, dim_idx],
                    semantic_evidence[:, dim_idx],
                    facial_calibrated[:, dim_idx],
                ],
                dim=-1,
            )
            dimension_vectors.append(mapper(fused))
        z = torch.stack(dimension_vectors, dim=1)
        student_representation = torch.einsum("bj,bjd->bd", rho, z)

        # Eq. (13): continuous, dimensional, and binary outputs.
        overall = self.overall_head(student_representation).squeeze(-1)
        dimension_scores = torch.cat(
            [torch.sigmoid(head(z[:, idx])) for idx, head in enumerate(self.dimension_heads)],
            dim=-1,
        )
        high_logit = self.high_identification_head(student_representation).squeeze(-1)
        high_probability = torch.sigmoid(high_logit)

        return {
            "overall": overall,
            "dimension_scores": dimension_scores,
            "high_logit": high_logit,
            "high_probability": high_probability,
            "assignment": assignment,
            "segment_reliability": segment_reliability,
            "omega": omega,
            "polarities": polarities,
            "mean_polarity": mean_polarity,
            "alpha": alpha,
            "semantic_evidence": semantic_evidence,
            "facial_raw": facial_raw,
            "facial_calibrated": facial_calibrated,
            "discrepancy": discrepancy,
            "visual_reliability": visual_reliability,
            "retention": retention,
            "rho": rho,
            "dimension_vectors": z,
            "student_representation": student_representation,
        }
