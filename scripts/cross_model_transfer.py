"""Cross-model probe transfer: is the tool-use signal architecturally universal?

Tests whether a probe trained on one model's hidden states can predict tool-use
on another model's hidden states via learned linear alignment.

Supports N models. All results saved to CSV/JSON for reproducibility.

Experimental design:
  1. CKA: measure representation similarity between all model pairs
  2. Ridge alignment + probe transfer for all (src, tgt) pairs
  3. Probe direction correlation for all pairs (with Pearson p-values)
  4. CCA dimensionality ablation (how many shared dims carry the signal?)
  5. Outlier robustness check (Phi activation clipping)

Usage:
    python scripts/cross_model_transfer.py --device cuda
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from scipy.stats import pearsonr
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data.splits import stratified_split
from src.training.determinism import seed_from, set_deterministic_seed

console = Console()

SEEDS = [42, 1337, 2024]
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)


def fit_ridge_alignment(X_src, X_tgt, align_idx, seed):
    """Fit Ridge mapping X_tgt -> X_src with α selected on a held-out slice of
    align_idx (no leakage of full alignment set into hyperparameter choice).

    1. Permute align_idx with `seed`, hold out the last 20 % as validation.
    2. Sweep α over RIDGE_ALPHAS, fit Ridge on the 80 % train portion, score
       MSE on the held-out 20 %.
    3. Refit Ridge on the *full* align_idx with the best α and return it.
    """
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

MODEL_CONFIGS = {
    "llama": {"h5": "data/hidden_states/llama-3.2-3b/bfcl_v4.h5", "layer": 26},
    "qwen": {"h5": "data/hidden_states/qwen2.5-3b-native/bfcl_v4.h5", "layer": 24},
    "phi": {"h5": "data/hidden_states/phi-3.5-mini/bfcl_v4.h5", "layer": 19},
    "qwen-7b": {"h5": "data/hidden_states/qwen2.5-7b-native/bfcl_v4.h5", "layer": 22},
    "mistral-7b": {"h5": "data/hidden_states/mistral-7b/bfcl_v4.h5", "layer": 24},
}


def train_and_predict(X_train, y_train, X_val, y_val, X_test, dim, device,
                      epochs=50, patience=5, seed=42):
    """Train a linear probe and return (probs, model_weights)."""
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
    b = model.bias.detach().cpu().numpy().ravel()
    return probs, (w, b)


def compute_metrics(y, probs):
    preds = (probs > 0.5).astype(int)
    return {
        "f1_tool": f1_score(y, preds, zero_division=0),
        "f1_no_tool": f1_score(y, preds, pos_label=0, zero_division=0),
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, probs) if len(set(y)) > 1 else 0.0,
    }


def linear_CKA(X, Y):
    """Compute Linear CKA between two representation matrices (N x D1, N x D2)."""
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(X.T @ Y, "fro") ** 2
    hsic_xx = np.linalg.norm(X.T @ X, "fro") ** 2
    hsic_yy = np.linalg.norm(Y.T @ Y, "fro") ** 2
    return hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + 1e-10)


# ─── Load all model data ────────────────────────────────────────────────────

def load_all_models(model_configs):
    """Load hidden states for all models, verify sample alignment."""
    data = {}
    ref_ids = None
    ref_cats = None
    ref_labels = None

    for name, cfg in model_configs.items():
        h5_path = cfg["h5"]
        if not Path(h5_path).exists():
            console.print(f"[yellow]Skipping {name}: {h5_path} not found[/yellow]")
            continue

        with h5py.File(h5_path, "r") as f:
            X = f["hidden_last"][:, cfg["layer"], :]
            sample_ids = f["sample_ids"][:].astype(str)
            cats = f["categories"][:].astype(str)
            labels = f["label_irrelevance"][:].astype(int)

        # Verify sample alignment across models
        if ref_ids is None:
            ref_ids = sample_ids
            ref_cats = cats
            ref_labels = labels
        else:
            if not np.array_equal(sample_ids, ref_ids):
                console.print(f"[red]ERROR: {name} sample IDs don't match reference![/red]")
                console.print(f"  Mismatches: {(sample_ids != ref_ids).sum()} / {len(ref_ids)}")
                continue

        data[name] = {
            "X": X,
            "dim": X.shape[1],
            "layer": cfg["layer"],
        }
        console.print(
            f"  {name}: shape={X.shape}, layer={cfg['layer']}, "
            f"range=[{X.min():.1f}, {X.max():.1f}]"
        )

    return data, ref_cats, ref_labels


# ─── TEST 1: CKA for all pairs ──────────────────────────────────────────────

def test_cka_all(data):
    """CKA between all model pairs."""
    console.print("\n[bold]TEST 1: CKA (Representation Similarity)[/bold]")
    names = sorted(data.keys())
    results = {}

    table = Table(title="Linear CKA")
    table.add_column("Pair")
    table.add_column("CKA")

    for a, b in combinations(names, 2):
        cka = linear_CKA(data[a]["X"].astype(np.float32), data[b]["X"].astype(np.float32))
        results[f"{a}↔{b}"] = cka
        table.add_row(f"{a} ↔ {b}", f"{cka:.4f}")

    console.print(table)
    return results


# ─── TEST 2: Ridge transfer for all pairs ────────────────────────────────────

def test_transfer_all(data, labels, cats, device):
    """Ridge alignment + probe transfer for all (src, tgt) pairs."""
    console.print("\n[bold]TEST 2: Cross-Model Probe Transfer (Ridge Alignment)[/bold]")
    names = sorted(data.keys())
    results = []

    for seed in SEEDS:
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)

        # Further split train into alignment + probe_train
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(train_idx))
        n_align = len(train_idx) // 3
        align_idx = train_idx[perm[:n_align]]
        probe_train_idx = train_idx[perm[n_align:]]

        # In-model baselines
        for name in names:
            X = data[name]["X"]
            dim = data[name]["dim"]
            tseed = seed_from("transfer_in", seed, name)
            probs, _ = train_and_predict(
                X[probe_train_idx], labels[probe_train_idx],
                X[val_idx], labels[val_idx],
                X[test_idx], dim, device, seed=tseed)
            m = compute_metrics(labels[test_idx], probs)
            results.append({"seed": seed, "src": name, "tgt": name, "method": "in-model",
                            "f1_macro": m["f1_macro"], "auc": m["roc_auc"]})

        # Cross-model transfers
        for src_name in names:
            for tgt_name in names:
                if src_name == tgt_name:
                    continue

                X_src = data[src_name]["X"]
                X_tgt = data[tgt_name]["X"]

                # Learn alignment: tgt → src space
                # α selected on held-out slice of align_idx (avoids leakage).
                ridge = fit_ridge_alignment(X_src, X_tgt, align_idx, seed=seed)

                # Train probe on src, test on aligned tgt
                X_tgt_as_src = ridge.predict(X_tgt[test_idx])
                tseed = seed_from("transfer_cross", seed, src_name, tgt_name)
                probs, _ = train_and_predict(
                    X_src[probe_train_idx], labels[probe_train_idx],
                    X_src[val_idx], labels[val_idx],
                    X_tgt_as_src, X_src.shape[1], device, seed=tseed)
                m = compute_metrics(labels[test_idx], probs)
                results.append({"seed": seed, "src": src_name, "tgt": tgt_name, "method": "ridge",
                                "f1_macro": m["f1_macro"], "auc": m["roc_auc"]})

    # Print summary table
    table = Table(title="Cross-Model Transfer (3 seeds)")
    table.add_column("Direction")
    table.add_column("F1 macro (mean±std)")
    table.add_column("AUC")
    table.add_column("Retention vs target")

    # Compute in-model baselines for retention calculation
    baselines = {}
    for name in names:
        vals = [r["f1_macro"] for r in results if r["src"] == name and r["tgt"] == name]
        baselines[name] = np.mean(vals)

    grouped = defaultdict(list)
    for r in results:
        key = (r["src"], r["tgt"], r["method"])
        grouped[key].append(r)

    for (src, tgt, method), rows in sorted(grouped.items()):
        f1s = [r["f1_macro"] for r in rows]
        aucs = [r["auc"] for r in rows]
        mean_f1 = np.mean(f1s)
        retention = mean_f1 / baselines[tgt] * 100 if tgt in baselines else 0
        ret_str = f"{retention:.1f}%" if src != tgt else "—"
        style = "bold" if src != tgt else ""
        table.add_row(
            f"{src}→{tgt}",
            f"{mean_f1:.4f}±{np.std(f1s):.3f}",
            f"{np.mean(aucs):.4f}±{np.std(aucs):.3f}",
            ret_str, style=style)

    console.print(table)
    return results


# ─── TEST 3: Probe direction correlation ─────────────────────────────────────

def test_direction_all(data, labels, cats, device):
    """Compare probe directions across all model pairs with Pearson p-values."""
    console.print("\n[bold]TEST 3: Probe Direction Correlation[/bold]")
    names = sorted(data.keys())
    results = {}

    for seed in SEEDS:
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)

        # Train independent probes on each model
        weights = {}
        for name in names:
            X = data[name]["X"]
            tseed = seed_from("direction", seed, name)
            _, (w, b) = train_and_predict(
                X[train_idx], labels[train_idx],
                X[val_idx], labels[val_idx],
                X[test_idx], data[name]["dim"], device, seed=tseed)
            # Project test samples onto probe direction
            weights[name] = X[test_idx] @ w

        # Compute correlations for all pairs
        for a, b in combinations(names, 2):
            r, p = pearsonr(weights[a], weights[b])
            key = f"{a}↔{b}"
            results.setdefault(key, []).append({"r": r, "p": p, "seed": seed})

    table = Table(title="Probe Direction Correlation (test-only projections)")
    table.add_column("Pair")
    table.add_column("r (mean±std)")
    table.add_column("p-value (max)")
    table.add_column("n_test")

    _, _, test_idx = stratified_split(cats, labels, seed=42)
    n_test = len(test_idx)

    for key, vals in sorted(results.items()):
        rs = [v["r"] for v in vals]
        ps = [v["p"] for v in vals]
        table.add_row(key, f"{np.mean(rs):.4f}±{np.std(rs):.4f}",
                       f"{max(ps):.2e}", str(n_test))

    console.print(table)
    return results


# ─── TEST 4: CCA dimensionality ablation ────────────────────────────────────

def test_cca_ablation(data, labels, cats, device, d_ccas=(4, 8, 16, 32, 64, 128),
                      output_dir=None):
    """How many shared CCA dimensions carry the tool-use signal?"""
    console.print("\n[bold]TEST 4: CCA Dimensionality Ablation[/bold]")
    names = sorted(data.keys())
    results = {}
    pairs = list(combinations(names, 2))
    t_test_start = time.time()

    partial_path = None
    if output_dir is not None:
        partial_path = Path(output_dir) / "cca_ablation_partial.json"
        partial_path.parent.mkdir(parents=True, exist_ok=True)

    for pair_idx, (a, b) in enumerate(pairs, 1):
        pair_key = f"{a}→{b}"
        results[pair_key] = {}
        t_pair_start = time.time()
        console.print(
            f"  [cyan]Pair {pair_idx}/{len(pairs)}: {pair_key}[/cyan] "
            f"(elapsed {(time.time()-t_test_start)/60:.1f}m)"
        )

        for d_cca in d_ccas:
            d_cca_actual = min(d_cca, data[a]["dim"], data[b]["dim"])
            pair_metrics = []

            for seed in SEEDS:
                train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)

                X_a = data[a]["X"].astype(np.float32)
                X_b = data[b]["X"].astype(np.float32)

                # Normalize to prevent SVD convergence issues (Phi has range [-5088, 2864])
                scaler_a = StandardScaler().fit(X_a[train_idx])
                scaler_b = StandardScaler().fit(X_b[train_idx])
                X_a_n = scaler_a.transform(X_a)
                X_b_n = scaler_b.transform(X_b)

                # Fit CCA on normalized train data
                t_fit = time.time()
                try:
                    cca = CCA(n_components=d_cca_actual, max_iter=2000)
                    cca.fit(X_a_n[train_idx], X_b_n[train_idx])

                    C_a_train, C_b_train = cca.transform(X_a_n[train_idx], X_b_n[train_idx])
                    C_a_val, C_b_val = cca.transform(X_a_n[val_idx], X_b_n[val_idx])
                    C_a_test, C_b_test = cca.transform(X_a_n[test_idx], X_b_n[test_idx])

                    # Train on a's CCA, test on b's CCA
                    tseed = seed_from("cca_abl", seed, a, b, d_cca)
                    probs, _ = train_and_predict(
                        C_a_train, labels[train_idx],
                        C_a_val, labels[val_idx],
                        C_b_test, d_cca_actual, device, seed=tseed)
                    m = compute_metrics(labels[test_idx], probs)
                    pair_metrics.append(m["f1_macro"])
                    console.print(
                        f"    d={d_cca:3d} seed={seed} "
                        f"t={time.time()-t_fit:6.1f}s F1={m['f1_macro']:.3f}"
                    )
                except np.linalg.LinAlgError as e:
                    console.print(
                        f"    [yellow]CCA SVD failed for {a}→{b} d={d_cca} "
                        f"seed={seed}: {e}[/yellow]"
                    )

            if pair_metrics:
                results[pair_key][d_cca] = {
                    "mean": float(np.mean(pair_metrics)),
                    "std": float(np.std(pair_metrics)),
                    "n_seeds": len(pair_metrics),
                }
            else:
                results[pair_key][d_cca] = {"mean": 0.0, "std": 0.0, "n_seeds": 0}

        pair_elapsed = time.time() - t_pair_start
        total_elapsed = time.time() - t_test_start
        avg_pair = total_elapsed / pair_idx
        eta = avg_pair * (len(pairs) - pair_idx)
        console.print(
            f"  [green]Pair {pair_idx}/{len(pairs)} done in {pair_elapsed/60:.1f}m. "
            f"Avg {avg_pair/60:.1f}m/pair. ETA {eta/60:.1f}m[/green]"
        )

        if partial_path is not None:
            with open(partial_path, "w") as f:
                json.dump({"completed_pairs": pair_idx,
                           "total_pairs": len(pairs),
                           "elapsed_sec": total_elapsed,
                           "results": results}, f, indent=2, default=str)

    # Print table
    table = Table(title="CCA Dimensionality Ablation (F1 macro)")
    table.add_column("d_CCA")
    for pair in sorted(results.keys()):
        table.add_column(pair)

    # Get in-model baselines for % calculation
    baselines = {}
    for name in names:
        vals = []
        for seed in SEEDS:
            train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)
            X = data[name]["X"]
            tseed = seed_from("cca_baseline", seed, name)
            probs, _ = train_and_predict(
                X[train_idx], labels[train_idx],
                X[val_idx], labels[val_idx],
                X[test_idx], data[name]["dim"], device, seed=tseed)
            vals.append(compute_metrics(labels[test_idx], probs)["f1_macro"])
        baselines[name] = np.mean(vals)

    for d_cca in d_ccas:
        row = [str(d_cca)]
        for pair in sorted(results.keys()):
            tgt = pair.split("→")[1]
            base = baselines.get(tgt, 1.0)
            m = results[pair][d_cca]
            pct = m["mean"] / base * 100
            row.append(f"{m['mean']:.3f} ({pct:.1f}%)")
        table.add_row(*row)

    console.print(table)
    return results


# ─── TEST 5: Outlier robustness (Phi) ────────────────────────────────────────

def test_outlier_robustness(data, labels, cats, device):
    """Test probe robustness to Phi's extreme activation outliers."""
    console.print("\n[bold]TEST 5: Outlier Robustness[/bold]")

    results = {"activation_ranges": {}}

    for name in sorted(data.keys()):
        X = data[name]["X"]
        results["activation_ranges"][name] = {
            "min": float(X.min()),
            "max": float(X.max()),
            "mean_abs": float(np.abs(X).mean()),
        }
        console.print(
            f"  {name}: range=[{X.min():.1f}, {X.max():.1f}], "
            f"mean_abs={np.abs(X).mean():.2f}"
        )

    # Test clipping for models with extreme ranges
    for name in sorted(data.keys()):
        X = data[name]["X"]
        x_range = float(X.max()) - float(X.min())
        if x_range < 100:
            continue  # only clip if extreme outliers exist

        console.print(f"\n  Clipping test for {name}:")

        # Compute clipping bounds from training set
        clip_metrics = {"raw": [], "clipped": []}
        for seed in SEEDS:
            train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)

            # Raw
            tseed = seed_from("outlier_raw", seed, name)
            probs_raw, _ = train_and_predict(
                X[train_idx], labels[train_idx],
                X[val_idx], labels[val_idx],
                X[test_idx], data[name]["dim"], device, seed=tseed)
            clip_metrics["raw"].append(compute_metrics(labels[test_idx], probs_raw)["f1_macro"])

            # Clipped at p1/p99 of TRAIN set
            p1 = np.percentile(X[train_idx], 1)
            p99 = np.percentile(X[train_idx], 99)
            X_clip = np.clip(X, p1, p99)
            tseed = seed_from("outlier_clip", seed, name)
            probs_clip, _ = train_and_predict(
                X_clip[train_idx], labels[train_idx],
                X_clip[val_idx], labels[val_idx],
                X_clip[test_idx], data[name]["dim"], device, seed=tseed)
            clip_metrics["clipped"].append(
                compute_metrics(labels[test_idx], probs_clip)["f1_macro"]
            )

        raw_mean = np.mean(clip_metrics["raw"])
        clip_mean = np.mean(clip_metrics["clipped"])
        delta = clip_mean - raw_mean
        console.print(f"    Raw F1 macro:     {raw_mean:.4f} ± {np.std(clip_metrics['raw']):.4f}")
        console.print(
            f"    Clipped F1 macro: {clip_mean:.4f} ± {np.std(clip_metrics['clipped']):.4f}"
        )
        console.print(f"    Delta:            {delta:+.4f}")

        results[f"{name}_clip_delta"] = delta
        results[f"{name}_raw_f1"] = raw_mean
        results[f"{name}_clipped_f1"] = clip_mean

    return results


# ─── Save results ────────────────────────────────────────────────────────────

def save_results(output_dir, transfer_results, cka_results, direction_results,
                 cca_results, outlier_results):
    """Save all results to CSV and JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Transfer results → CSV
    if transfer_results:
        fieldnames = list(transfer_results[0].keys())
        with open(output_dir / "transfer_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(transfer_results)

    # Everything else → JSON
    robustness = {
        "cka": cka_results,
        "direction_correlations": {
            k: [{"r": v["r"], "p": v["p"], "seed": v["seed"]} for v in vals]
            for k, vals in direction_results.items()
        },
        "cca_ablation": cca_results,
        "outlier_robustness": outlier_results,
    }
    with open(output_dir / "robustness_tests.json", "w") as f:
        json.dump(robustness, f, indent=2, default=str)

    console.print(f"\n[green]Results saved to {output_dir}/[/green]")


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Cross-model probe transfer experiments")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="results/phase1/cross_model")
    parser.add_argument("--models", nargs="*", default=None,
                        help="Model names to include (default: all available)")
    parser.add_argument("--skip-cca", action="store_true",
                        help="Skip the CCA dimensionality ablation (slow on 5+ models)")
    args = parser.parse_args()
    set_deterministic_seed(42)

    console.print("[bold magenta]CROSS-MODEL TRANSFER EXPERIMENT[/bold magenta]")

    # Filter models if specified
    configs = MODEL_CONFIGS
    if args.models:
        configs = {k: v for k, v in MODEL_CONFIGS.items() if k in args.models}
    console.print(f"Models: {list(configs.keys())}")

    # Load all models and verify alignment
    data, cats, labels = load_all_models(configs)
    if len(data) < 2:
        console.print("[red]Need at least 2 models for cross-model transfer[/red]")
        return

    console.print(f"Labels: {(labels==1).sum()} tool_needed / {(labels==0).sum()} no_tool")

    # Run all tests (save partial results if any test fails)
    cka_results = test_cka_all(data)
    transfer_results = test_transfer_all(data, labels, cats, args.device)
    direction_results = test_direction_all(data, labels, cats, args.device)

    # Persist Tests 1-3 before entering long-running CCA so a kill is recoverable
    save_results(args.output_dir, transfer_results, cka_results,
                 direction_results, {}, {})

    cca_results = {}
    if args.skip_cca:
        console.print("[yellow]Skipping CCA ablation (--skip-cca)[/yellow]")
    else:
        try:
            cca_results = test_cca_ablation(
                data, labels, cats, args.device, output_dir=args.output_dir)
        except Exception as e:
            console.print(f"[red]CCA ablation failed: {e}[/red]")

    # Re-save with CCA before Test 5
    save_results(args.output_dir, transfer_results, cka_results,
                 direction_results, cca_results, {})

    outlier_results = {}
    try:
        outlier_results = test_outlier_robustness(data, labels, cats, args.device)
    except Exception as e:
        console.print(f"[red]Outlier robustness failed: {e}[/red]")

    # Save everything
    save_results(args.output_dir, transfer_results, cka_results,
                 direction_results, cca_results, outlier_results)

    # Summary
    console.print(f"\n{'='*60}")
    console.print("[bold green]SUMMARY[/bold green]")
    names = sorted(data.keys())

    # CKA
    for pair, cka in cka_results.items():
        console.print(f"  CKA {pair}: {cka:.4f}")

    # Transfer retention
    baselines = {}
    for name in names:
        vals = [r["f1_macro"] for r in transfer_results if r["src"] == name and r["tgt"] == name]
        baselines[name] = np.mean(vals)
        console.print(f"  In-model {name}: {baselines[name]:.4f}")

    cross_drops = []
    for src in names:
        for tgt in names:
            if src == tgt:
                continue
            vals = [r["f1_macro"] for r in transfer_results if r["src"] == src and r["tgt"] == tgt]
            mean_f1 = np.mean(vals)
            ret = mean_f1 / baselines[tgt] * 100
            drop = baselines[tgt] - mean_f1
            cross_drops.append(drop)
            console.print(f"  {src}→{tgt}: {mean_f1:.4f} (retention={ret:.1f}%, drop={drop:.4f})")

    console.print(
        f"\n  Mean cross-model drop: {np.mean(cross_drops):.4f} ± {np.std(cross_drops):.4f}"
    )
    console.print(f"  Max drop: {max(cross_drops):.4f}")

    # Direction correlations
    for pair, vals in sorted(direction_results.items()):
        rs = [v["r"] for v in vals]
        console.print(f"  Direction correlation {pair}: r={np.mean(rs):.4f}±{np.std(rs):.4f}")

    console.print(f"\n{'='*60}")
    console.print("[bold green]EXPERIMENT COMPLETE[/bold green]")


if __name__ == "__main__":
    main()
