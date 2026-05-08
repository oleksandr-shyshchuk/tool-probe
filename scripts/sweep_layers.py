"""Layer-wise probe sweep across all layers, tasks, pooling strategies, and seeds.

Trains a linear probe on each layer independently and records metrics.
This is the cheapest and most informative experiment.

Usage:
    python scripts/sweep_layers.py \
        --h5 data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \
        --output results/phase1/llama-3.2-3b/layer_sweep.csv \
        --seeds 42 1337 2024
"""

import argparse
import csv
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.progress import Progress
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from src.data.splits import stratified_split
from src.training.determinism import seed_from, set_deterministic_seed

console = Console()

SEEDS = [42, 1337, 2024]
TASKS = ["irrelevance"]  # tool_selection added later when we have proper labels
POOLINGS = ["last", "mean"]  # assistant = last for now


def train_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    epochs: int = 50,
    batch_size: int = 64,
    patience: int = 5,
    task: str = "irrelevance",
    device: str = "cuda",
    seed: int = 42,
) -> tuple[nn.Module, dict]:
    """Train a linear probe and return best model + metrics on val set."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    input_dim = X_train.shape[1]
    num_classes = 1 if task == "irrelevance" else int(y_train.max()) + 1

    model = nn.Linear(input_dim, num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if task == "irrelevance":
        # Compute class weights for imbalanced data
        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.CrossEntropyLoss()

    # Prepare data
    X_t = torch.from_numpy(X_train).float()
    if task == "irrelevance":
        y_t = torch.from_numpy(y_train).float().unsqueeze(1)
    else:
        y_t = torch.from_numpy(y_train).long()
    train_ds = TensorDataset(X_t, y_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_v = torch.from_numpy(X_val).float().to(device)
    y_v_np = y_val

    best_val_f1 = -1
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validate
        model.eval()
        with torch.no_grad():
            logits = model(X_v)
            if task == "irrelevance":
                preds = (torch.sigmoid(logits) > 0.5).cpu().numpy().ravel()
            else:
                preds = logits.argmax(dim=1).cpu().numpy()

        f1 = f1_score(y_v_np, preds, average="macro", zero_division=0)
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model, {"best_epoch": epoch - wait, "best_val_f1": best_val_f1}


def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray, task: str, device: str) -> dict:
    """Evaluate probe on a set and return metrics."""
    model.eval()
    X_t = torch.from_numpy(X).float().to(device)

    with torch.no_grad():
        logits = model(X_t)
        if task == "irrelevance":
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            preds = (probs > 0.5).astype(int)
        else:
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

    metrics = {
        "accuracy": accuracy_score(y, preds),
        "f1": f1_score(y, preds, zero_division=0),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
    }

    if task == "irrelevance":
        # Minority class (no_tool=0) and macro metrics
        metrics["f1_no_tool"] = f1_score(y, preds, pos_label=0, zero_division=0)
        metrics["f1_macro"] = f1_score(y, preds, average="macro", zero_division=0)
        try:
            metrics["roc_auc"] = roc_auc_score(y, probs)
        except ValueError:
            metrics["roc_auc"] = 0.0

    return metrics


def run_sweep(h5_path: str, output_path: str, seeds: list[int], device: str):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        num_layers = f.attrs["num_layers"]
        hidden_dim = f.attrs["hidden_dim"]
        model_key = f.attrs["model_key"]
        N = f.attrs["num_samples"]

        categories = f["categories"][:].astype(str)
        labels_irr = f["label_irrelevance"][:].astype(int)

        console.print(f"[bold]Layer sweep: {model_key}[/bold]")
        console.print(f"  Samples: {N}, Layers: {num_layers}, Dim: {hidden_dim}")
        n_pos_dist = int((labels_irr == 1).sum())
        n_neg_dist = int((labels_irr == 0).sum())
        console.print(f"  Irrelevance distribution: {n_pos_dist} pos / {n_neg_dist} neg")

        results = []

        with Progress() as progress:
            total = len(seeds) * len(POOLINGS) * num_layers
            task_bar = progress.add_task("Sweep", total=total)

            for seed in seeds:
                train_idx, val_idx, test_idx = stratified_split(
                    categories, labels_irr, seed=seed,
                )

                for pooling in POOLINGS:
                    ds_key = f"hidden_{pooling}"

                    for layer in range(num_layers):
                        t0 = time.perf_counter()

                        # Load single layer data
                        X = f[ds_key][:, layer, :]  # [N, D]
                        X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
                        y_train = labels_irr[train_idx]
                        y_val = labels_irr[val_idx]
                        y_test = labels_irr[test_idx]

                        # Train
                        train_seed = seed_from(seed, layer, pooling)
                        model_probe, train_info = train_linear_probe(
                            X_train, y_train, X_val, y_val,
                            task="irrelevance", device=device, seed=train_seed,
                        )

                        # Evaluate on test
                        test_metrics = evaluate(model_probe, X_test, y_test, "irrelevance", device)
                        dt = time.perf_counter() - t0

                        row = {
                            "model": model_key,
                            "task": "irrelevance",
                            "pooling": pooling,
                            "layer": layer,
                            "seed": seed,
                            "train_time_s": round(dt, 2),
                            "best_epoch": train_info["best_epoch"],
                            **{f"test_{k}": round(v, 4) for k, v in test_metrics.items()},
                        }
                        results.append(row)
                        progress.advance(task_bar)

    # Write CSV
    fieldnames = list(results[0].keys())
    with open(output, "w", newline="") as csvf:
        writer = csv.DictWriter(csvf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    console.print(f"\n[green]Saved {len(results)} rows to {output}[/green]")

    # Print summary: mean test_f1 per layer (averaged across seeds and poolings)
    console.print("\n[bold]Summary (mean test F1 across seeds, last-token pooling):[/bold]")
    for layer in range(num_layers):
        f1s = [r["test_f1"] for r in results if r["layer"] == layer and r["pooling"] == "last"]
        mean_f1 = np.mean(f1s)
        bar = "█" * int(mean_f1 * 40)
        console.print(f"  Layer {layer:2d}: {mean_f1:.3f} {bar}")


def main():
    parser = argparse.ArgumentParser(description="Layer-wise probe sweep")
    parser.add_argument("--h5", required=True, help="HDF5 file with hidden states")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    set_deterministic_seed(42)

    run_sweep(args.h5, args.output, args.seeds, args.device)


if __name__ == "__main__":
    main()
