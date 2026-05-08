"""Evaluate the linear probe on the EXACT same test split as the LoRA FT models.

Trains a probe on the saved `bfcl_v4_splits.npz` train+val for seed=42 and
evaluates it on the saved `test_42` split (522 samples) — the same 522 IDs
that `data/finetune/seed42/test_ids.json` uses, so probe and FT numbers are
directly comparable.

Outputs:
    results/phase2/probe_same_test/<model>/results.json
        f1_macro, f1_tool, f1_no_tool, recall_no_tool, precision_no_tool,
        bootstrap CI for each, n_seeds, seed details.

Usage:
    python scripts/eval_probe_same_test.py --model-key llama-3.2-3b --layer 26
    python scripts/eval_probe_same_test.py --model-key qwen2.5-3b-native --layer 24
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.training.determinism import set_deterministic_seed

console = Console()

SEEDS = [42, 1337, 2024]


def train_probe(X_train, y_train, X_val, y_val, dim, device, seed):
    """Train linear probe with same hyperparams as probe_robustness.py."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = nn.Linear(dim, 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pw = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    X_t = torch.from_numpy(X_train).float()
    y_t = torch.from_numpy(y_train).float().unsqueeze(1)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=64, shuffle=True)
    X_v = torch.from_numpy(X_val).float().to(device)

    best_f1 = -1
    best_state = None
    wait = 0
    for ep in range(50):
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
            preds = (torch.sigmoid(model(X_v)) > 0.5).cpu().numpy().ravel()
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


def eval_with_bootstrap(probs, y, n_bootstrap=10000, seed=42):
    preds = (probs > 0.5).astype(int)
    metrics = {
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
        "f1_tool": f1_score(y, preds, zero_division=0),
        "f1_no_tool": f1_score(y, preds, pos_label=0, zero_division=0),
        "recall_no_tool": recall_score(y, preds, pos_label=0, zero_division=0),
        "precision_no_tool": precision_score(y, preds, pos_label=0, zero_division=0),
        "recall_tool": recall_score(y, preds, zero_division=0),
        "precision_tool": precision_score(y, preds, zero_division=0),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y, probs))
    except ValueError:
        metrics["roc_auc"] = 0.0

    rng = np.random.RandomState(seed)
    n = len(y)
    boots = {k: [] for k in ["f1_macro", "f1_no_tool", "recall_no_tool", "precision_no_tool"]}
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        p = preds[idx]
        yb = y[idx]
        boots["f1_macro"].append(f1_score(yb, p, average="macro", zero_division=0))
        boots["f1_no_tool"].append(f1_score(yb, p, pos_label=0, zero_division=0))
        boots["recall_no_tool"].append(recall_score(yb, p, pos_label=0, zero_division=0))
        boots["precision_no_tool"].append(precision_score(yb, p, pos_label=0, zero_division=0))
    cis = {}
    for k, vals in boots.items():
        cis[f"{k}_ci_lo"] = float(np.percentile(vals, 2.5))
        cis[f"{k}_ci_hi"] = float(np.percentile(vals, 97.5))
    return {**{k: float(v) for k, v in metrics.items()}, **cis}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--splits", default="data/splits/bfcl_v4_splits.npz")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    set_deterministic_seed(42)

    h5_path = f"data/hidden_states/{args.model_key}/bfcl_v4.h5"
    output = Path(args.output or f"results/phase2/probe_same_test/{args.model_key}")
    output.mkdir(parents=True, exist_ok=True)

    console.print(
        f"[bold]Probe on FT-equivalent test set: {args.model_key} "
        f"(layer {args.layer})[/bold]"
    )
    console.print(f"  Hidden states: {h5_path}")
    console.print(f"  Splits: {args.splits} (using seed=42 train/val/test indices)")

    # Load saved splits (the same that LoRA FT used)
    splits = np.load(args.splits, allow_pickle=True)
    train_idx = splits["train_42"]
    val_idx = splits["val_42"]
    test_idx = splits["test_42"]
    sample_ids_split = splits["sample_ids"]
    n_test = len(test_idx)

    # Load hidden states
    with h5py.File(h5_path, "r") as f:
        hidden_dim = int(f.attrs["hidden_dim"])
        sample_ids_h5 = f["sample_ids"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        X = f["hidden_last"][:, args.layer, :]

    # Sample-id ordering check — splits.npz and h5 must agree
    if not np.array_equal(sample_ids_h5, sample_ids_split):
        raise RuntimeError(
            f"sample_ids in {h5_path} differ from {args.splits}. "
            "Either re-extract hidden states or re-save splits with the same ordering."
        )

    # Cross-check: test_42 sample_ids match the FT test_ids.json
    ft_ids_path = Path("data/finetune/seed42/test_ids.json")
    if ft_ids_path.exists():
        ft_test_ids = set(json.load(open(ft_ids_path)))
        h5_test_ids = set(sample_ids_h5[test_idx])
        if h5_test_ids != ft_test_ids:
            raise RuntimeError(
                f"saved test_42 split (n={len(h5_test_ids)}) does not match "
                f"FT test_ids.json (n={len(ft_test_ids)}). "
                f"intersection={len(h5_test_ids & ft_test_ids)}"
            )
        console.print(
            f"  [green]Verified: saved test_42 == FT test_ids.json[/green] "
            f"(n={len(ft_test_ids)})"
        )

    # Multi-seed training: same train/val/test indices, different probe init seed.
    # The split is fixed (FT-equivalent); only probe weights vary across seeds.
    all_probs = []
    seed_metrics = []
    for seed in SEEDS:
        console.print(f"\n  Training probe (init seed={seed})...")
        probe = train_probe(
            X[train_idx], labels[train_idx],
            X[val_idx], labels[val_idx],
            hidden_dim, args.device, seed=seed,
        )
        with torch.no_grad():
            X_te = torch.from_numpy(X[test_idx]).float().to(args.device)
            probs = torch.sigmoid(probe(X_te)).cpu().numpy().ravel()
        m = eval_with_bootstrap(probs, labels[test_idx], n_bootstrap=10000, seed=seed)
        seed_metrics.append({"seed": seed, **m})
        console.print(
            f"    F1 macro={m['f1_macro']:.4f}  "
            f"recall_nt={m['recall_no_tool']:.4f}  "
            f"prec_nt={m['precision_no_tool']:.4f}"
        )
        all_probs.append(probs)

    # Pooled multi-seed bootstrap (same test set, average predictions across seeds)
    probs_mean = np.mean(all_probs, axis=0)
    pooled = eval_with_bootstrap(probs_mean, labels[test_idx], n_bootstrap=10000, seed=42)

    # Aggregate per-seed (mean ± std)
    agg = {}
    for k in ["f1_macro", "f1_tool", "f1_no_tool", "recall_no_tool",
              "precision_no_tool", "roc_auc"]:
        vals = [s[k] for s in seed_metrics]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))

    # Print summary table
    table = Table(title=f"Probe vs FT-test, {args.model_key} (n_test={n_test})")
    table.add_column("Metric")
    table.add_column("Per-seed mean ± std")
    table.add_column("Pooled probs 95% CI")
    for k in ["f1_macro", "f1_no_tool", "recall_no_tool", "precision_no_tool"]:
        table.add_row(
            k,
            f"{agg[f'{k}_mean']:.4f} ± {agg[f'{k}_std']:.4f}",
            f"[{pooled.get(f'{k}_ci_lo', 0):.4f}, {pooled.get(f'{k}_ci_hi', 0):.4f}]",
        )
    console.print(table)

    out = {
        "model_key": args.model_key,
        "layer": args.layer,
        "n_test": int(n_test),
        "test_set_source": "bfcl_v4_splits.npz:test_42 (= data/finetune/seed42/test_ids.json)",
        "seeds": SEEDS,
        "per_seed": seed_metrics,
        "aggregate_per_seed": agg,
        "pooled_probs_metrics": pooled,
    }
    with open(output / "results.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    console.print(f"\n[green]Saved {output}/results.json[/green]")


if __name__ == "__main__":
    main()
