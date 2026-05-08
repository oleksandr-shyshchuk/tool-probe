"""Learning curve: probe F1_macro vs train_size.

Trains a linear probe at varying training-set sizes (subsampled from the
canonical seed=42 train split) on the same val/test split, measures plateau.
Closes the sample/parameter ratio concern (Llama linear probe ~0.79
sample/param) by showing whether performance saturates well below the full
2431-sample training set.

Usage:
    python scripts/learning_curve.py \\
        --h5 data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \\
        --layer 26 \\
        --output results/phase2/learning_curve/llama-3.2-3b.csv \\
        --device cuda
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.splits import stratified_split
from src.training.determinism import seed_from, set_deterministic_seed

console = Console()

DEFAULT_TRAIN_SIZES = [200, 500, 1000, 1500, 2000, 2431]
DEFAULT_SEEDS = [42, 1337, 2024]


def train_probe(X_train, y_train, X_val, y_val, dim, device, seed):
    torch.manual_seed(int(seed))
    model = nn.Linear(int(dim), 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    pw = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt = torch.from_numpy(X_train).float()
    yt = torch.from_numpy(y_train).float().unsqueeze(1)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=64, shuffle=True)
    Xv = torch.from_numpy(X_val).float().to(device)

    best_f1, best_state, wait = -1.0, None, 0
    for _ in range(50):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = crit(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            preds = (torch.sigmoid(model(Xv)) > 0.5).cpu().numpy().ravel()
        f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def subsample_stratified(idx, cats, labels, target_n, seed):
    """Pick `target_n` indices from `idx`, stratified on (category, label).

    Falls back to category-only stratification per stratum if a stratum has
    too few samples to satisfy proportional allocation.
    """
    rng = np.random.RandomState(seed_from("ls_subsample", seed, target_n))
    if target_n >= len(idx):
        return idx
    strat_key = np.array([f"{cats[i]}_{labels[i]}" for i in idx])
    unique_keys, counts = np.unique(strat_key, return_counts=True)
    # Proportional allocation, with a floor of 1 sample per stratum where possible
    fractions = counts / counts.sum()
    per_stratum = np.maximum((fractions * target_n).round().astype(int), 1)
    # Trim/pad to exactly target_n
    while per_stratum.sum() > target_n:
        biggest = np.argmax(per_stratum)
        per_stratum[biggest] -= 1
    while per_stratum.sum() < target_n:
        biggest = np.argmin(per_stratum / np.maximum(counts, 1))
        per_stratum[biggest] += 1
    selected = []
    for k, n in zip(unique_keys, per_stratum):
        bucket = idx[strat_key == k]
        n_actual = min(n, len(bucket))
        if n_actual == 0:
            continue
        chosen = rng.choice(bucket, size=n_actual, replace=False)
        selected.append(chosen)
    selected = np.concatenate(selected)
    if len(selected) > target_n:
        selected = rng.choice(selected, size=target_n, replace=False)
    return np.sort(selected)


def main():
    parser = argparse.ArgumentParser(description="Probe learning curve (F1 vs train_size)")
    parser.add_argument("--h5", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train-sizes", nargs="+", type=int, default=DEFAULT_TRAIN_SIZES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    args = parser.parse_args()
    set_deterministic_seed(42)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.h5, "r") as f:
        hidden_dim = int(f.attrs["hidden_dim"])
        model_key = f.attrs["model_key"]
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        X = f["hidden_last"][:, args.layer, :]

    console.print(f"[bold magenta]LEARNING CURVE: {model_key} (layer {args.layer})[/bold magenta]")
    console.print(f"  Hidden dim: {hidden_dim}, total samples: {len(labels)}")

    rows = []
    for seed in args.seeds:
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)
        max_train = len(train_idx)
        for n_target in args.train_sizes:
            actual_n = min(n_target, max_train)
            sub_idx = subsample_stratified(train_idx, cats, labels, actual_n, seed)
            tseed = seed_from("ls_train", seed, n_target, args.layer)
            probe = train_probe(
                X[sub_idx], labels[sub_idx],
                X[val_idx], labels[val_idx],
                hidden_dim, args.device, tseed,
            )
            with torch.no_grad():
                Xt = torch.from_numpy(X[test_idx]).float().to(args.device)
                probs = torch.sigmoid(probe(Xt)).cpu().numpy().ravel()
            preds = (probs > 0.5).astype(int)
            f1m = f1_score(labels[test_idx], preds, average="macro", zero_division=0)
            f1n = f1_score(labels[test_idx], preds, pos_label=0, zero_division=0)
            rcl = recall_score(labels[test_idx], preds, pos_label=0, zero_division=0)
            rows.append({
                "seed": int(seed),
                "train_size_target": int(n_target),
                "train_size_actual": int(actual_n),
                "test_n": int(len(test_idx)),
                "f1_macro": round(float(f1m), 4),
                "f1_no_tool": round(float(f1n), 4),
                "recall_no_tool": round(float(rcl), 4),
                "samples_per_param": round(float(actual_n / hidden_dim), 3),
            })
            console.print(
                f"  seed={seed} n={actual_n}: F1_macro={f1m:.4f}, "
                f"F1_no_tool={f1n:.4f}, recall_no_tool={rcl:.4f}, "
                f"samples/param={actual_n/hidden_dim:.2f}"
            )

    # Aggregate per train-size
    table = Table(title=f"Learning Curve: {model_key} (layer {args.layer})")
    table.add_column("train_size", justify="right")
    table.add_column("samples/param", justify="right")
    table.add_column("F1_macro mean ± std", justify="right")
    table.add_column("F1_no_tool mean ± std", justify="right")
    table.add_column("recall_no_tool mean ± std", justify="right")

    sizes_seen = sorted({r["train_size_actual"] for r in rows})
    for n in sizes_seen:
        sub = [r for r in rows if r["train_size_actual"] == n]
        f1m = np.array([r["f1_macro"] for r in sub])
        f1n = np.array([r["f1_no_tool"] for r in sub])
        rcl = np.array([r["recall_no_tool"] for r in sub])
        table.add_row(
            str(n),
            f"{n/hidden_dim:.2f}",
            f"{f1m.mean():.4f} ± {f1m.std():.4f}",
            f"{f1n.mean():.4f} ± {f1n.std():.4f}",
            f"{rcl.mean():.4f} ± {rcl.std():.4f}",
        )
    console.print(table)

    with open(out, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    console.print(f"\n[green]Saved {out}[/green]")


if __name__ == "__main__":
    main()
