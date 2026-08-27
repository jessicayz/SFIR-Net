from __future__ import annotations

import math
import random
from typing import Dict, Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.stats import pearsonr, spearmanr

from config import SFIRConfig
from losses import compute_sfir_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch: Dict, device: torch.device) -> Dict:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _safe_corr(fn, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return float("nan")
    return float(fn(y_true, y_pred)[0])


def compute_metrics(
    overall_true: np.ndarray,
    overall_pred: np.ndarray,
    class_true: np.ndarray,
    class_prob: np.ndarray,
    dimension_true: np.ndarray | None = None,
    dimension_pred: np.ndarray | None = None,
) -> Dict[str, float]:
    class_pred = (class_prob >= 0.5).astype(np.int64)
    mae = float(np.mean(np.abs(overall_true - overall_pred)))
    rmse = float(np.sqrt(np.mean((overall_true - overall_pred) ** 2)))
    pearson = _safe_corr(pearsonr, overall_true, overall_pred)
    spearman = _safe_corr(spearmanr, overall_true, overall_pred)
    accuracy = float(accuracy_score(class_true, class_pred))
    macro_f1 = float(f1_score(class_true, class_pred, average="macro", zero_division=0))
    try:
        auc = float(roc_auc_score(class_true, class_prob))
    except ValueError:
        auc = float("nan")
    result = {
        "mae": mae,
        "rmse": rmse,
        "pearson": pearson,
        "spearman": spearman,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "auc": auc,
    }
    if dimension_true is not None and dimension_pred is not None:
        result["dimension_mae"] = float(np.mean(np.abs(dimension_true - dimension_pred)))
    return result


def train_one_epoch(
    model: torch.nn.Module,
    loader: Iterable,
    optimizer: torch.optim.Optimizer,
    cfg: SFIRConfig,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    totals = {key: 0.0 for key in ["total", "reg", "dim", "cls", "con", "stab"]}
    samples = 0
    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch)
        losses = compute_sfir_loss(outputs, batch, cfg)
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError("Non-finite training loss detected.")
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        optimizer.step()

        batch_size = batch["overall_target"].shape[0]
        samples += batch_size
        for key in totals:
            totals[key] += float(losses[key].detach()) * batch_size
    return {key: value / max(samples, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: Iterable,
    cfg: SFIRConfig,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    losses_acc = {key: 0.0 for key in ["total", "reg", "dim", "cls", "con", "stab"]}
    samples = 0
    overall_true, overall_pred, class_true, class_prob = [], [], [], []
    dimension_true, dimension_pred = [], []

    for batch in loader:
        batch = move_batch(batch, device)
        outputs = model(batch)
        losses = compute_sfir_loss(outputs, batch, cfg)
        batch_size = batch["overall_target"].shape[0]
        samples += batch_size
        for key in losses_acc:
            losses_acc[key] += float(losses[key]) * batch_size
        overall_true.append(batch["overall_target"].cpu().numpy())
        overall_pred.append(outputs["overall"].cpu().numpy())
        class_true.append(batch["class_target"].cpu().numpy())
        class_prob.append(outputs["high_probability"].cpu().numpy())
        dimension_true.append(batch["dimension_target"].cpu().numpy())
        dimension_pred.append(outputs["dimension_scores"].cpu().numpy())

    metrics = compute_metrics(
        np.concatenate(overall_true),
        np.concatenate(overall_pred),
        np.concatenate(class_true).astype(np.int64),
        np.concatenate(class_prob),
        np.concatenate(dimension_true),
        np.concatenate(dimension_pred),
    )
    metrics.update({f"loss_{k}": v / max(samples, 1) for k, v in losses_acc.items()})
    return metrics
