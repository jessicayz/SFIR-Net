from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

from config import SFIRConfig
from data import SFIRFeatureDataset, collate_sfir
from model import SFIRNet
from train import set_seed, train_one_epoch, evaluate


def make_synthetic_dataset(cfg: SFIRConfig, n: int = 96, seed: int = 7) -> SFIRFeatureDataset:
    """Create correlated mock data for implementation validation only."""
    generator = torch.Generator().manual_seed(seed)
    samples = []
    for idx in range(n):
        # Balanced mock classes preserve the manuscript's >=0.70 high-identification rule.
        if idx % 2 == 0:
            latent = 0.25 + 0.35 * torch.rand(cfg.num_dimensions, generator=generator)
        else:
            latent = 0.76 + 0.20 * torch.rand(cfg.num_dimensions, generator=generator)
        overall = float((0.25 * latent.sum()).clamp(0, 1))
        class_target = float(overall >= 0.70)
        text_len = int(torch.randint(1, 9, (1,), generator=generator))
        face_len = int(torch.randint(1, 17, (1,), generator=generator))

        q = torch.randn(cfg.num_dimensions, cfg.scale_dim, generator=generator) * 0.20
        q[:, 0] = latent
        g = torch.randn(cfg.num_dimensions, cfg.question_dim, generator=generator) * 0.20
        g[:, 0] = latent
        e = torch.randn(text_len, cfg.text_dim, generator=generator) * 0.25
        e[:, 0] += latent.mean()
        h = torch.randn(face_len, cfg.face_dim, generator=generator) * 0.25
        h[:, 0] += latent.mean()
        m = torch.randn(cfg.background_dim, generator=generator) * 0.25

        samples.append(
            {
                "sample_id": f"S{idx:04d}",
                "q": q,
                "g": g,
                "e": e,
                "h": h,
                "m": m,
                "overall_target": overall,
                "dimension_target": latent,
                "class_target": class_target,
            }
        )
    return SFIRFeatureDataset(samples)


@torch.no_grad()
def validate_forward_invariants(model: SFIRNet, batch: Dict, device: torch.device) -> None:
    """Check normalization identities implied by equations (2), (3), (6), and (11)."""
    tensor_batch = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    outputs = model(tensor_batch)
    text_mask = tensor_batch["text_mask"].bool()
    face_mask = tensor_batch["face_mask"].bool()

    valid_assignment_sum = outputs["assignment"].sum(dim=-1)[text_mask]
    if not torch.allclose(valid_assignment_sum, torch.ones_like(valid_assignment_sum), atol=1e-4):
        raise AssertionError("Eq. (2) assignment weights do not sum to one over dimensions.")

    omega_sum = outputs["omega"].sum(dim=1)
    if not torch.allclose(omega_sum, torch.ones_like(omega_sum), atol=1e-4):
        raise AssertionError("Eq. (3) normalized evidence weights do not sum to one over segments.")

    alpha_sum = outputs["alpha"].sum(dim=1)
    if not torch.allclose(alpha_sum, torch.ones_like(alpha_sum), atol=1e-4):
        raise AssertionError("Eq. (6) temporal weights do not sum to one over visual segments.")

    rho_sum = outputs["rho"].sum(dim=-1)
    if not torch.allclose(rho_sum, torch.ones_like(rho_sum), atol=1e-4):
        raise AssertionError("Eq. (11) dimension fusion weights do not sum to one.")

    for key, value in outputs.items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite values detected in model output: {key}")


def run_cross_validation(
    dataset: SFIRFeatureDataset,
    cfg: SFIRConfig,
    folds: int = 3,
    epochs: int | None = None,
    device: str | None = None,
) -> Dict:
    epochs = cfg.epochs if epochs is None else epochs
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    labels = np.asarray([int(x["class_target"]) for x in dataset.samples])
    class_counts = np.bincount(labels, minlength=2)
    if np.any(class_counts < folds):
        raise ValueError(
            f"Each class needs at least {folds} samples for StratifiedKFold; "
            f"observed counts={class_counts.tolist()}."
        )
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=cfg.seed)
    fold_results: List[Dict[str, float]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(np.arange(len(dataset)), labels), start=1):
        set_seed(cfg.seed + fold_idx)
        train_loader = DataLoader(
            Subset(dataset, train_idx.tolist()),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            collate_fn=collate_sfir,
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx.tolist()),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            collate_fn=collate_sfir,
        )

        model = SFIRNet(cfg).to(device_obj)
        validate_forward_invariants(model, next(iter(val_loader)), device_obj)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )

        best_state = None
        best_loss = float("inf")
        for _ in range(epochs):
            train_one_epoch(model, train_loader, optimizer, cfg, device_obj)
            current = evaluate(model, val_loader, cfg, device_obj)
            if current["loss_total"] < best_loss:
                best_loss = current["loss_total"]
                best_state = copy.deepcopy(model.state_dict())

        if best_state is not None:
            model.load_state_dict(best_state)
        metrics = evaluate(model, val_loader, cfg, device_obj)
        metrics["fold"] = fold_idx
        fold_results.append(metrics)

    numeric_keys = [k for k in fold_results[0] if k != "fold"]
    mean_metrics = {
        key: float(np.nanmean([row[key] for row in fold_results])) for key in numeric_keys
    }
    std_metrics = {
        key: float(np.nanstd([row[key] for row in fold_results])) for key in numeric_keys
    }
    return {"folds": fold_results, "mean": mean_metrics, "std": std_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="SFIR-Net K-fold cross-validation")
    parser.add_argument("--data", type=str, default=None, help="Path to a .pt feature dataset")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--output", type=str, default="cv_results.json")
    parser.add_argument("--synthetic-size", type=int, default=96)
    args = parser.parse_args()

    cfg = SFIRConfig()
    if args.learning_rate is not None:
        cfg.learning_rate = args.learning_rate
    if args.data:
        dataset = SFIRFeatureDataset.from_pt(args.data)
    else:
        dataset = make_synthetic_dataset(cfg, n=args.synthetic_size)

    results = run_cross_validation(dataset, cfg, args.folds, args.epochs, args.device)
    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["mean"], indent=2))


if __name__ == "__main__":
    main()
