"""Probe training loop with early stopping and wandb logging.

LEGACY — this is the .npy-format trainer used by `scripts/train_probe.py`. All
headline paper numbers come from per-script local trainers (`scripts/sweep_layers.py`,
`scripts/probe_robustness.py`, `scripts/cross_model_transfer.py`,
`scripts/compare_architectures.py`, `scripts/learning_curve.py`,
`scripts/eval_probe_same_test.py`, `scripts/benchmark_probe.py`,
`scripts/activation_patching.py`, `scripts/multiturn_eval.py`). Those operate on the
HDF5 pipeline and use stratified splits + `BCEWithLogitsLoss(pos_weight=...)`. This
file mirrors the same recipe: class-balanced loss for the binary relevance task,
stratified train/val/test split, deterministic seeding. If you need the canonical
results, prefer the HDF5 scripts above.
"""

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset


@dataclass
class TrainConfig:
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    early_stopping_patience: int = 5
    val_split: float = 0.15
    test_split: float = 0.15
    seed: int = 42


@dataclass
class TrainResult:
    best_val_loss: float
    best_epoch: int
    test_metrics: dict
    train_time_s: float


def train_probe(
    model: nn.Module,
    dataset,
    config: TrainConfig,
    task: str = "relevance",
    device: str = "cuda",
    wandb_run=None,
) -> TrainResult:
    """Train a probe model with early stopping.

    Args:
        model: probe model
        dataset: ProbeDataset
        config: training configuration
        task: "relevance" (binary BCE) or "tool_selection" (multi-label BCE)
        device: "cuda" or "cpu"
        wandb_run: optional wandb run for logging

    Returns:
        TrainResult with metrics
    """
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    n = len(dataset)
    indices = np.arange(n)

    # Stratified train/val/test split. For the binary `relevance` task we
    # stratify on the class label so each split keeps the same pos/neg ratio
    # (matches the HDF5 pipeline; original `random_split` could leave a
    # split with degenerate class balance on small datasets). For
    # multi-label `tool_selection` we fall back to non-stratified because
    # there is no single class label to stratify on.
    raw_labels = dataset.labels
    labels_np = raw_labels.numpy() if torch.is_tensor(raw_labels) else np.asarray(raw_labels)
    if task == "relevance" and labels_np.ndim >= 1:
        strat_key = labels_np.reshape(-1).astype(int)
    else:
        strat_key = None

    trainval_idx, test_idx = train_test_split(
        indices,
        test_size=config.test_split,
        random_state=config.seed,
        stratify=strat_key,
    )
    val_size_relative = config.val_split / max(1.0 - config.test_split, 1e-6)
    strat_key_tv = strat_key[trainval_idx] if strat_key is not None else None
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=val_size_relative,
        random_state=config.seed,
        stratify=strat_key_tv,
    )

    train_ds = Subset(dataset, train_idx.tolist())
    val_ds = Subset(dataset, val_idx.tolist())
    test_ds = Subset(dataset, test_idx.tolist())

    n_train, n_val, n_test = len(train_ds), len(val_ds), len(test_ds)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size)

    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
    )

    # Class-imbalance-aware loss (matches the HDF5 pipeline; CLAUDE.md notes
    # this is required for the binary irrelevance task). For multi-label
    # `tool_selection` use unweighted BCE — a global pos_weight would not
    # capture per-tool imbalance and is left to the caller.
    if task == "relevance":
        train_labels = labels_np[train_idx].reshape(-1).astype(int)
        n_pos = int(train_labels.sum())
        n_neg = int(len(train_labels) - n_pos)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device, dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0

    t0 = time.perf_counter()

    for epoch in range(config.epochs):
        # Train
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= n_train

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)
        val_loss /= n_val

        if wandb_run:
            wandb_run.log({"train_loss": train_loss, "val_loss": val_loss, "epoch": epoch})

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                break

    train_time = time.perf_counter() - t0

    # Load best model and evaluate on test set
    model.load_state_dict(best_state)
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(y.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    test_metrics = compute_metrics(all_preds, all_labels, task)
    test_metrics["best_epoch"] = best_epoch
    test_metrics["best_val_loss"] = best_val_loss
    test_metrics["train_time_s"] = round(train_time, 2)
    test_metrics["n_train"] = n_train
    test_metrics["n_val"] = n_val
    test_metrics["n_test"] = n_test

    if wandb_run:
        wandb_run.log({f"test/{k}": v for k, v in test_metrics.items()})

    return TrainResult(
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        test_metrics=test_metrics,
        train_time_s=train_time,
    )


def compute_metrics(preds: np.ndarray, labels: np.ndarray, task: str) -> dict:
    """Compute classification metrics."""
    if task == "relevance":
        # Binary classification
        preds_flat = preds.ravel()
        labels_flat = labels.ravel()
        return {
            "accuracy": round(accuracy_score(labels_flat, preds_flat), 4),
            "precision": round(precision_score(labels_flat, preds_flat, zero_division=0), 4),
            "recall": round(recall_score(labels_flat, preds_flat, zero_division=0), 4),
            "f1": round(f1_score(labels_flat, preds_flat, zero_division=0), 4),
        }
    else:
        # Multi-label
        return {
            "accuracy_sample": round(accuracy_score(labels, preds), 4),
            "f1_micro": round(f1_score(labels, preds, average="micro", zero_division=0), 4),
            "f1_macro": round(f1_score(labels, preds, average="macro", zero_division=0), 4),
            "f1_weighted": round(f1_score(labels, preds, average="weighted", zero_division=0), 4),
            "precision_micro": round(
                precision_score(labels, preds, average="micro", zero_division=0), 4,
            ),
            "recall_micro": round(recall_score(labels, preds, average="micro", zero_division=0), 4),
        }
