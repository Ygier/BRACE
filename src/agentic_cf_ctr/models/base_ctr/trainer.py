"""Training loop for custom PyTorch Base CTR models."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from agentic_cf_ctr.common.io_utils import ensure_dir, read_json
from agentic_cf_ctr.common.metrics import compute_auc, compute_logloss
from agentic_cf_ctr.common.seed import set_seed
from agentic_cf_ctr.models.base_ctr.dataset import BaseCTRDataset, base_ctr_collate_fn
from agentic_cf_ctr.models.base_ctr.model_factory import build_base_ctr_model, normalize_model_name

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def _device_from_config(config: dict[str, Any]) -> torch.device:
    configured = str(config.get("device", "cpu"))
    if configured == "auto":
        configured = "cuda" if torch.cuda.is_available() else "cpu"
    if configured.startswith("cuda") and not torch.cuda.is_available():
        configured = "cpu"
    return torch.device(configured)


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _progress(
    iterable: Any,
    *,
    enabled: bool,
    desc: str,
    leave: bool = True,
) -> Any:
    if enabled and tqdm is not None:
        return tqdm(iterable, desc=desc, leave=leave)
    return iterable


def _evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    show_progress: bool = False,
) -> dict[str, float]:
    model.eval()
    labels: list[float] = []
    scores: list[float] = []
    with torch.no_grad():
        for batch in _progress(data_loader, enabled=show_progress, desc="Validate", leave=False):
            batch = _move_batch_to_device(batch, device)
            outputs = model(batch)
            labels.extend(batch["label"].detach().cpu().numpy().tolist())
            scores.extend(outputs["score"].detach().cpu().numpy().tolist())
    return {
        "auc": compute_auc(labels, scores),
        "logloss": compute_logloss(labels, scores),
    }


def _is_better(
    metrics: dict[str, float],
    best_metrics: dict[str, float] | None,
    monitor_metric: str,
) -> bool:
    if best_metrics is None:
        return True
    if monitor_metric == "auc":
        current_auc = metrics["auc"]
        best_auc = best_metrics["auc"]
        if math.isnan(current_auc):
            return False
        if math.isnan(best_auc):
            return True
        return current_auc > best_auc
    if monitor_metric == "logloss":
        return metrics["logloss"] < best_metrics["logloss"]
    raise ValueError(f"Unsupported monitor_metric: {monitor_metric}. Expected auc or logloss.")


def train_base_ctr(config: dict[str, Any]) -> dict[str, Any]:
    """Train a custom Base CTR backbone and select by validation metrics."""
    set_seed(int(config.get("seed", 42)))
    device = _device_from_config(config)
    model_name = normalize_model_name(config)
    feature_vocab = read_json(config["feature_vocab_path"])
    max_history_len = int(config.get("max_history_len", 50))

    train_dataset = BaseCTRDataset(
        config["train_path"],
        feature_vocab=feature_vocab,
        max_history_len=max_history_len,
    )
    val_dataset = BaseCTRDataset(
        config["val_path"],
        feature_vocab=feature_vocab,
        encoder=train_dataset.encoder,
        max_history_len=max_history_len,
    )

    batch_size = int(config.get("batch_size", 256))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=base_ctr_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=base_ctr_collate_fn,
    )

    model = build_base_ctr_model(
        feature_cardinalities=train_dataset.encoder.cardinalities(),
        config=config,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 1e-3)))
    criterion = nn.BCEWithLogitsLoss()
    checkpoint_path = Path(config["checkpoint_path"])
    ensure_dir(checkpoint_path.parent)

    best_metrics: dict[str, float] | None = None
    best_epoch = -1
    epochs_without_improvement = 0
    patience = int(config.get("patience", 3))
    epochs = int(config.get("epochs", 10))
    show_progress = bool(config.get("show_progress", True))
    monitor_metric = str(config.get("monitor_metric", "logloss"))
    lambda_align = float(config.get("lambda_align", 0.0))

    epoch_iterator = _progress(
        range(epochs),
        enabled=show_progress,
        desc=f"{model_name} epochs",
    )
    for epoch in epoch_iterator:
        model.train()
        train_losses: list[float] = []
        train_iterator = _progress(
            train_loader,
            enabled=show_progress,
            desc=f"Train {epoch + 1}/{epochs}",
            leave=False,
        )
        for batch in train_iterator:
            batch = _move_batch_to_device(batch, device)
            optimizer.zero_grad()
            outputs = model(batch)
            loss = criterion(outputs["logit"], batch["label"])
            aux_loss = outputs.get("aux_loss") if isinstance(outputs, dict) else None
            if aux_loss is not None:
                loss = loss + lambda_align * aux_loss
            loss.backward()
            optimizer.step()
            loss_value = float(loss.detach().cpu().item())
            train_losses.append(loss_value)
            if show_progress and tqdm is not None:
                train_iterator.set_postfix(loss=f"{loss_value:.4f}")

        val_metrics = _evaluate(model, val_loader, device, show_progress=show_progress)
        val_metrics["train_loss"] = float(np.mean(train_losses)) if train_losses else 0.0

        if _is_better(val_metrics, best_metrics, monitor_metric):
            best_metrics = val_metrics
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "encoder": train_dataset.encoder.to_dict(),
                    "feature_cardinalities": train_dataset.encoder.cardinalities(),
                    "config": config,
                    "model_name": model_name,
                    "model_version": f"{model_name}_v1",
                    "best_epoch": best_epoch,
                    "best_metrics": best_metrics,
                    "monitor_metric": monitor_metric,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

        if show_progress and tqdm is not None:
            epoch_iterator.set_postfix(
                train_loss=f"{val_metrics['train_loss']:.4f}",
                val_auc=f"{val_metrics['auc']:.4f}",
                val_logloss=f"{val_metrics['logloss']:.4f}",
                best_epoch=best_epoch,
                monitor=monitor_metric,
            )

    return {
        "checkpoint_path": str(checkpoint_path),
        "best_epoch": best_epoch,
        "best_metrics": best_metrics or {},
    }


def train_deepfm(config: dict[str, Any]) -> dict[str, Any]:
    """Train the DeepFM CTR backbone."""
    config = dict(config)
    config.setdefault("model_name", "deepfm")
    return train_base_ctr(config)
