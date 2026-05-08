"""Cross-scale probe transfer: Qwen-3B <-> Qwen-7B.

Tests whether a probe trained on one scale can predict tool-use on another
via learned linear alignment (Ridge regression).

Includes all sanity checks:
  1. In-model baselines (both scales)
  2. Ridge alignment both directions (3B→7B, 7B→3B)
  3. Shuffled Ridge baseline (should give ~chance)
  4. CKA between scales
  5. Direction correlation (independent probes, Pearson r)
  6. Outlier robustness (clipping)

Usage:
    python scripts/cross_scale_transfer.py \
        --h5-3b data/hidden_states/qwen2.5-3b-native/bfcl_v4.h5 \
        --layer-3b 24 \
        --h5-7b data/hidden_states/qwen2.5-7b-native/bfcl_v4.h5 \
        --layer-7b 20 \
        --output results/phase2/cross_scale \
        --device cuda
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.splits import stratified_split
from src.training.determinism import seed_from, set_deterministic_seed

console = Console()

SEEDS = [42, 1337, 2024]
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)


def fit_ridge_alignment(X_src, X_tgt, align_idx, seed):
    """Fit Ridge X_tgt -> X_src with α picked on a held-out slice of align_idx."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(align_idx))
    n_val = max(1, int(round(0.2 * len(align_idx))))
    val_local = perm[-n_val:]
    train_local = perm[:-n_val]
    sub_train = align_idx[train_local]
    sub_val = align_idx[val_local]

    best_alpha = RIDGE_ALPHAS[0]
    best_mse = np.inf
    for alpha in RIDGE_ALPHAS:
        r = Ridge(alpha=alpha)
        r.fit(X_tgt[sub_train], X_src[sub_train])
        pred = r.predict(X_tgt[sub_val])
        mse = float(np.mean((pred - X_src[sub_val]) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    final = Ridge(alpha=best_alpha)
    final.fit(X_tgt[align_idx], X_src[align_idx])
    return final


def train_and_predict(X_train, y_train, X_val, y_val, X_test, dim, device,
                      epochs=50, patience=5, seed=42):
    """Train a linear probe and return (probs, weights)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = nn.Linear(dim, 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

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

    for ep in range(epochs):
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
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    X_te = torch.from_numpy(X_test).float().to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(X_te)).cpu().numpy().ravel()

    w = model.weight.detach().cpu().numpy().ravel()
    return probs, w


def compute_metrics(y, probs):
    preds = (probs > 0.5).astype(int)
    return {
        "f1_tool": f1_score(y, preds, zero_division=0),
        "f1_no_tool": f1_score(y, preds, pos_label=0, zero_division=0),
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, probs) if len(set(y)) > 1 else 0.0,
    }


def linear_CKA(X, Y):
    """Linear CKA between two representation matrices."""
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(X.T @ Y, "fro") ** 2
    hsic_xx = np.linalg.norm(X.T @ X, "fro") ** 2
    hsic_yy = np.linalg.norm(Y.T @ Y, "fro") ** 2
    return hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-10)


def main():
    parser = argparse.ArgumentParser(description="Cross-scale probe transfer: Qwen 3B <-> 7B")
    parser.add_argument("--h5-3b", required=True, help="Qwen-3B HDF5 file")
    parser.add_argument("--layer-3b", type=int, required=True, help="Best layer for 3B")
    parser.add_argument("--h5-7b", required=True, help="Qwen-7B HDF5 file")
    parser.add_argument("--layer-7b", type=int, required=True, help="Best layer for 7B")
    parser.add_argument("--output", default="results/phase2/cross_scale")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    set_deterministic_seed(42)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    console.print("[bold magenta]CROSS-SCALE TRANSFER: Qwen-3B <-> Qwen-7B[/bold magenta]")

    # Load data
    with h5py.File(args.h5_3b, "r") as f:
        X_3b = f["hidden_last"][:, args.layer_3b, :]
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        ids_3b = f["sample_ids"][:].astype(str)

    with h5py.File(args.h5_7b, "r") as f:
        X_7b = f["hidden_last"][:, args.layer_7b, :]
        ids_7b = f["sample_ids"][:].astype(str)

    # Verify alignment
    assert np.array_equal(ids_3b, ids_7b), "Sample IDs don't match between 3B and 7B!"

    console.print(f"  3B: shape={X_3b.shape}, layer={args.layer_3b}")
    console.print(f"  7B: shape={X_7b.shape}, layer={args.layer_7b}")
    console.print(f"  3B range: [{X_3b.min():.1f}, {X_3b.max():.1f}]")
    console.print(f"  7B range: [{X_7b.min():.1f}, {X_7b.max():.1f}]")
    console.print(f"  Labels: {(labels==1).sum()} tool / {(labels==0).sum()} no_tool")

    # ─── TEST 1: CKA ──────────────────────────────────────────────────────
    console.print("\n[bold]TEST 1: CKA (Representation Similarity)[/bold]")
    cka = linear_CKA(X_3b.astype(np.float32), X_7b.astype(np.float32))
    console.print(f"  CKA(3B, 7B): {cka:.4f}")

    # ─── TEST 2: In-model baselines + Ridge transfer ──────────────────────
    console.print("\n[bold]TEST 2: In-Model Baselines + Ridge Transfer[/bold]")
    transfer_results = []

    for seed in SEEDS:
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)

        # Split train into alignment + probe_train
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(train_idx))
        n_align = len(train_idx) // 3
        align_idx = train_idx[perm[:n_align]]
        probe_train_idx = train_idx[perm[n_align:]]

        # In-model baselines
        for name, X, dim in [("3B", X_3b, X_3b.shape[1]), ("7B", X_7b, X_7b.shape[1])]:
            tseed = seed_from("cs_in", seed, name)
            probs, _ = train_and_predict(
                X[probe_train_idx], labels[probe_train_idx],
                X[val_idx], labels[val_idx],
                X[test_idx], dim, args.device, seed=tseed)
            m = compute_metrics(labels[test_idx], probs)
            transfer_results.append({
                "seed": seed, "direction": f"{name}→{name}",
                "method": "in-model", **m,
            })

        # Ridge: 3B→7B (train probe on 3B, align 7B→3B space, test on aligned 7B)
        ridge_3to7 = fit_ridge_alignment(X_3b, X_7b, align_idx, seed=seed)
        X_7b_as_3b = ridge_3to7.predict(X_7b[test_idx])
        tseed = seed_from("cs_ridge", seed, "3B→7B")
        probs, _ = train_and_predict(
            X_3b[probe_train_idx], labels[probe_train_idx],
            X_3b[val_idx], labels[val_idx],
            X_7b_as_3b, X_3b.shape[1], args.device, seed=tseed)
        m = compute_metrics(labels[test_idx], probs)
        transfer_results.append({
            "seed": seed, "direction": "3B→7B",
            "method": "ridge", **m,
        })

        # Ridge: 7B→3B (train probe on 7B, align 3B→7B space, test on aligned 3B)
        ridge_7to3 = fit_ridge_alignment(X_7b, X_3b, align_idx, seed=seed)
        X_3b_as_7b = ridge_7to3.predict(X_3b[test_idx])
        tseed = seed_from("cs_ridge", seed, "7B→3B")
        probs, _ = train_and_predict(
            X_7b[probe_train_idx], labels[probe_train_idx],
            X_7b[val_idx], labels[val_idx],
            X_3b_as_7b, X_7b.shape[1], args.device, seed=tseed)
        m = compute_metrics(labels[test_idx], probs)
        transfer_results.append({
            "seed": seed, "direction": "7B→3B",
            "method": "ridge", **m,
        })

        # ─── Shuffled Ridge baseline ──────────────────────────────────────
        # Permute align_idx pairing between src and tgt so Ridge fits noise.
        shuffled_align = align_idx[rng.permutation(len(align_idx))]
        ridge_shuf = Ridge(alpha=1.0)  # α tuning not meaningful for shuffled fit
        ridge_shuf.fit(X_7b[shuffled_align], X_3b[align_idx])
        X_7b_shuf = ridge_shuf.predict(X_7b[test_idx])
        tseed = seed_from("cs_shuf", seed)
        probs, _ = train_and_predict(
            X_3b[probe_train_idx], labels[probe_train_idx],
            X_3b[val_idx], labels[val_idx],
            X_7b_shuf, X_3b.shape[1], args.device, seed=tseed)
        m = compute_metrics(labels[test_idx], probs)
        transfer_results.append({
            "seed": seed, "direction": "shuffled",
            "method": "shuffled_ridge", **m,
        })

    # Print transfer table
    table = Table(title="Cross-Scale Transfer (3 seeds)")
    table.add_column("Direction")
    table.add_column("F1 macro (mean±std)")
    table.add_column("AUC")
    table.add_column("Retention vs target")

    # Compute baselines
    baselines = {}
    for name in ["3B", "7B"]:
        vals = [r["f1_macro"] for r in transfer_results
                if r["direction"] == f"{name}→{name}"]
        baselines[name] = np.mean(vals)

    grouped = defaultdict(list)
    for r in transfer_results:
        grouped[r["direction"]].append(r)

    for direction, rows in sorted(grouped.items()):
        f1s = [r["f1_macro"] for r in rows]
        aucs = [r["roc_auc"] for r in rows]
        mean_f1 = np.mean(f1s)

        if direction == "3B→7B":
            ret = mean_f1 / baselines["7B"] * 100
            ret_str = f"{ret:.1f}%"
        elif direction == "7B→3B":
            ret = mean_f1 / baselines["3B"] * 100
            ret_str = f"{ret:.1f}%"
        else:
            ret_str = "—"

        style = "bold" if "→" in direction and "shuffled" not in direction else ""
        table.add_row(
            direction,
            f"{mean_f1:.4f}±{np.std(f1s):.3f}",
            f"{np.mean(aucs):.4f}±{np.std(aucs):.3f}",
            ret_str, style=style)

    console.print(table)

    # ─── TEST 3: Direction correlation ────────────────────────────────────
    console.print("\n[bold]TEST 3: Probe Direction Correlation (3B vs 7B)[/bold]")
    direction_results = []

    for seed in SEEDS:
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)

        tseed_3b = seed_from("cs_dir", seed, "3B")
        _, w_3b = train_and_predict(
            X_3b[train_idx], labels[train_idx],
            X_3b[val_idx], labels[val_idx],
            X_3b[test_idx], X_3b.shape[1], args.device, seed=tseed_3b)

        tseed_7b = seed_from("cs_dir", seed, "7B")
        _, w_7b = train_and_predict(
            X_7b[train_idx], labels[train_idx],
            X_7b[val_idx], labels[val_idx],
            X_7b[test_idx], X_7b.shape[1], args.device, seed=tseed_7b)

        # Project test samples onto respective probe directions
        proj_3b = X_3b[test_idx] @ w_3b
        proj_7b = X_7b[test_idx] @ w_7b
        r, p = pearsonr(proj_3b, proj_7b)
        direction_results.append({"seed": seed, "r": r, "p": p})
        console.print(f"  Seed {seed}: r={r:.4f}, p={p:.2e}")

    rs = [d["r"] for d in direction_results]
    ps = [d["p"] for d in direction_results]
    console.print(
        f"  [green]Mean r={np.mean(rs):.4f}±{np.std(rs):.4f}, max p={max(ps):.2e}[/green]"
    )

    # ─── TEST 4: Outlier robustness ────────────────────────────────────────
    console.print("\n[bold]TEST 4: Outlier Robustness (Activation Clipping)[/bold]")
    for name, X in [("3B", X_3b), ("7B", X_7b)]:
        x_range = float(X.max()) - float(X.min())
        console.print(
            f"  {name}: range=[{X.min():.1f}, {X.max():.1f}], "
            f"mean_abs={np.abs(X).mean():.2f}"
        )
        if x_range > 100:
            # Test clipping
            clip_results = {"raw": [], "clipped": []}
            for seed in SEEDS:
                train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)
                dim = X.shape[1]

                tseed = seed_from("cs_clip_raw", seed, name)
                probs_raw, _ = train_and_predict(
                    X[train_idx], labels[train_idx],
                    X[val_idx], labels[val_idx],
                    X[test_idx], dim, args.device, seed=tseed)
                m_raw = compute_metrics(labels[test_idx], probs_raw)
                clip_results["raw"].append(m_raw["f1_macro"])

                p1 = np.percentile(X[train_idx], 1)
                p99 = np.percentile(X[train_idx], 99)
                X_clip = np.clip(X, p1, p99)
                tseed = seed_from("cs_clip_clip", seed, name)
                probs_clip, _ = train_and_predict(
                    X_clip[train_idx], labels[train_idx],
                    X_clip[val_idx], labels[val_idx],
                    X_clip[test_idx], dim, args.device, seed=tseed)
                m_clip = compute_metrics(labels[test_idx], probs_clip)
                clip_results["clipped"].append(m_clip["f1_macro"])

            raw_mean = np.mean(clip_results["raw"])
            clip_mean = np.mean(clip_results["clipped"])
            delta = clip_mean - raw_mean
            console.print(
                f"    Raw: {raw_mean:.4f}, Clipped: {clip_mean:.4f}, "
                f"Δ={delta:+.4f}"
            )

    # ─── Save results ─────────────────────────────────────────────────────
    # Transfer CSV
    if transfer_results:
        with open(output / "transfer_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(transfer_results[0].keys()))
            writer.writeheader()
            writer.writerows(transfer_results)

    # Summary JSON
    summary = {
        "cka_3b_7b": float(cka),
        "direction_correlation": {
            "mean_r": float(np.mean(rs)),
            "std_r": float(np.std(rs)),
            "max_p": float(max(ps)),
        },
        "baselines": {k: float(v) for k, v in baselines.items()},
        "transfer_retention": {},
    }

    for direction in ["3B→7B", "7B→3B"]:
        vals = [r["f1_macro"] for r in transfer_results if r["direction"] == direction]
        tgt = "7B" if "→7B" in direction else "3B"
        mean_f1 = np.mean(vals)
        summary["transfer_retention"][direction] = {
            "f1_macro": float(mean_f1),
            "retention_pct": float(mean_f1 / baselines[tgt] * 100),
        }

    shuffled_vals = [r["f1_macro"] for r in transfer_results if r["method"] == "shuffled_ridge"]
    summary["shuffled_baseline_f1"] = float(np.mean(shuffled_vals))

    with open(output / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    console.print(f"\n[green]Results saved to {output}/[/green]")

    # ─── Final summary ──────────────────────────────────────────────────
    console.print(f"\n{'='*60}")
    console.print("[bold green]CROSS-SCALE SUMMARY[/bold green]")
    console.print(f"  CKA(3B, 7B): {cka:.4f}")
    console.print(f"  In-model 3B: {baselines['3B']:.4f}")
    console.print(f"  In-model 7B: {baselines['7B']:.4f}")
    for direction in ["3B→7B", "7B→3B"]:
        r = summary["transfer_retention"][direction]
        console.print(f"  {direction}: {r['f1_macro']:.4f} (retention {r['retention_pct']:.1f}%)")
    console.print(f"  Shuffled baseline: {summary['shuffled_baseline_f1']:.4f}")
    console.print(f"  Direction correlation: r={np.mean(rs):.4f}")
    console.print(f"{'='*60}")


if __name__ == "__main__":
    main()
