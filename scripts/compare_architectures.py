"""Compare probe architectures on top layers.

Tests linear, MLP, multi-layer concat, and shuffled-label control
on the best layers from the sweep, with bootstrap CIs.

Usage:
    python scripts/compare_architectures.py \
        --h5 data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \
        --layers 15 22 26 \
        --output results/phase1/llama-3.2-3b/arch_comparison.csv
"""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.splits import stratified_split
from src.training.determinism import seed_from, set_deterministic_seed

console = Console()

SEEDS = [42, 1337, 2024]
SHUFFLED_EXTRA_SEEDS = [7, 13, 99, 256, 512, 777, 1000]  # 10 total for shuffled control


class MLPProbe(nn.Module):
    def __init__(self, input_dim, num_classes=1, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class MultiLayerConcatProbe(nn.Module):
    """Concatenates hidden states from multiple layers."""

    def __init__(self, input_dim_per_layer, num_layers, num_classes=1):
        super().__init__()
        self.linear = nn.Linear(input_dim_per_layer * num_layers, num_classes)

    def forward(self, x):
        return self.linear(x)


def train_probe(
    model, X_train, y_train, X_val, y_val,
    lr=3e-3, wd=0.01, epochs=50, bs=64, patience=5, device="cpu", seed=42,
):
    """Train any probe model. Returns (best_model, best_val_f1_macro)."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    X_t = torch.from_numpy(X_train).float()
    y_t = torch.from_numpy(y_train).float().unsqueeze(1)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=bs, shuffle=True)
    X_v = torch.from_numpy(X_val).float().to(device)

    best_f1 = -1
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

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
    return model, float(best_f1)


def get_test_preds(model, X, device="cpu"):
    """Forward-pass only. Returns probs (after sigmoid)."""
    model.eval()
    X_t = torch.from_numpy(X).float().to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(X_t)).cpu().numpy().ravel()
    return probs


def paired_bootstrap_delta_f1(probs_a, probs_b, y, n_bootstrap=10000, seed=42):
    """Paired per-sample bootstrap on Δ F1_macro (model_a − model_b).

    Same resampled indices are used for both models — that is what makes the
    bootstrap *paired*. With n=522 test samples and 10 000 resamples we get a
    distribution over the per-test-sample uncertainty in F1, which is the
    correct frame for "is linear vs MLP a real difference on this test set?".
    Replaces the (seed × layer) Wilcoxon (n=9) which violates i.i.d. because
    test splits are shared across layers at fixed seed.

    Two p-values are returned:

    - `p_value_centered_asl` — the canonical bootstrap-test p-value for
      H0: Δ = 0 (Efron–Tibshirani §16, "achieved significance level").
      Centres the bootstrap distribution at 0 by subtracting the observed Δ,
      then counts how often the centred resampled |Δ*| meets or exceeds the
      observed |Δ|. This is the number a reviewer expects to see.
    - `p_value_percentile` — the percentile-method p-value used in prior
      versions (`2 * min(P(Δ* ≤ 0), P(Δ* ≥ 0))`). Kept for backward
      comparison; ties at zero are counted on both sides, so this estimate
      is conservative.

    The percentile-method 95% CI is unchanged.
    """
    rng = np.random.RandomState(seed)
    n = len(y)
    preds_a = (probs_a > 0.5).astype(int)
    preds_b = (probs_b > 0.5).astype(int)
    deltas = np.empty(n_bootstrap, dtype=np.float32)
    for i in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        f1_a = f1_score(y[idx], preds_a[idx], average="macro", zero_division=0)
        f1_b = f1_score(y[idx], preds_b[idx], average="macro", zero_division=0)
        deltas[i] = f1_a - f1_b
    obs_delta = float(
        f1_score(y, preds_a, average="macro", zero_division=0)
        - f1_score(y, preds_b, average="macro", zero_division=0)
    )

    # Centered ASL p-value: shift bootstrap distribution to H0=0, count
    # |Δ*_centered| ≥ |Δ_obs|. Uses the (B+1) plus-one correction so the
    # estimator never returns exactly 0.
    centered = deltas - obs_delta
    extreme_count = int(np.sum(np.abs(centered) >= abs(obs_delta)))
    p_centered = (extreme_count + 1) / (n_bootstrap + 1)

    p_percentile = float(min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())))

    return {
        "observed": obs_delta,
        "mean": float(deltas.mean()),
        "ci_lo": float(np.percentile(deltas, 2.5)),
        "ci_hi": float(np.percentile(deltas, 97.5)),
        "p_value_centered_asl": float(p_centered),
        "p_value_percentile": p_percentile,
        # Backward-compat alias — older callers expect `p_value_two_sided`;
        # we now point it at the canonical centered ASL p-value.
        "p_value_two_sided": float(p_centered),
    }


def evaluate_with_bootstrap(model, X, y, device="cpu", n_bootstrap=1000, bootstrap_seed=42):
    """Evaluate with bootstrap confidence intervals."""
    model.eval()
    X_t = torch.from_numpy(X).float().to(device)

    with torch.no_grad():
        logits = model(X_t)
        probs = torch.sigmoid(logits).cpu().numpy().ravel()
    preds = (probs > 0.5).astype(int)

    # Point estimates — majority class (tool_needed=1), minority (no_tool=0), macro
    metrics = {
        "f1": f1_score(y, preds, zero_division=0),
        "f1_no_tool": f1_score(y, preds, pos_label=0, zero_division=0),
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "recall_no_tool": recall_score(y, preds, pos_label=0, zero_division=0),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y, probs)
    except ValueError:
        metrics["roc_auc"] = 0.0

    # Bootstrap CIs (unique seed per evaluation to decorrelate)
    rng = np.random.RandomState(bootstrap_seed)
    boot_f1s = []
    boot_f1_macros = []
    boot_recall_no_tools = []
    n = len(y)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        boot_f1s.append(f1_score(y[idx], preds[idx], zero_division=0))
        boot_f1_macros.append(f1_score(y[idx], preds[idx], average="macro", zero_division=0))
        boot_recall_no_tools.append(recall_score(y[idx], preds[idx], pos_label=0, zero_division=0))
    metrics["f1_ci_lo"] = np.percentile(boot_f1s, 2.5)
    metrics["f1_ci_hi"] = np.percentile(boot_f1s, 97.5)
    metrics["f1_macro_ci_lo"] = np.percentile(boot_f1_macros, 2.5)
    metrics["f1_macro_ci_hi"] = np.percentile(boot_f1_macros, 97.5)
    metrics["recall_no_tool_ci_lo"] = np.percentile(boot_recall_no_tools, 2.5)
    metrics["recall_no_tool_ci_hi"] = np.percentile(boot_recall_no_tools, 97.5)

    return metrics


def run(h5_path: str, layers: list[int], output_path: str, device: str):
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    results = []
    # Per-(seed, layer) prediction cache — needed for paired bootstrap on
    # Δ F1 (linear vs MLP). Keyed as preds_cache[(seed, layer)] = {
    #   "y_test": ..., "linear": probs, "mlp": probs }
    preds_cache: dict[tuple[int, int], dict] = {}

    with h5py.File(h5_path, "r") as f:
        model_key = f.attrs["model_key"]
        hidden_dim = f.attrs["hidden_dim"]
        categories = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)

        console.print(f"[bold]Architecture comparison: {model_key}[/bold]")
        console.print(f"  Layers: {layers}, Dim: {hidden_dim}")

        for seed in SEEDS:
            train_idx, val_idx, test_idx = stratified_split(categories, labels, seed=seed)

            for layer in layers:
                X_single = f["hidden_last"][:, layer, :]
                X_train = X_single[train_idx]
                X_val = X_single[val_idx]
                X_test = X_single[test_idx]
                y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]

                # A. Linear probe
                tseed = seed_from(seed, layer, "linear")
                probe = nn.Linear(hidden_dim, 1)
                probe, val_f1 = train_probe(
                    probe, X_train, y_train, X_val, y_val, device=device, seed=tseed
                )
                bseed = seed_from(seed, layer, "linear", "boot")
                m = evaluate_with_bootstrap(
                    probe, X_test, y_test, device=device, bootstrap_seed=bseed
                )
                linear_probs_test = get_test_preds(probe, X_test, device=device)
                results.append({"model": model_key, "arch": "linear", "layer": layer,
                                "seed": seed, "params": hidden_dim + 1,
                                "val_f1_macro": round(val_f1, 4),
                                **{f"test_{k}": round(v, 4) for k, v in m.items()}})

                # B. MLP probe
                tseed = seed_from(seed, layer, "mlp")
                probe = MLPProbe(hidden_dim)
                probe, val_f1 = train_probe(
                    probe, X_train, y_train, X_val, y_val, device=device, seed=tseed
                )
                bseed = seed_from(seed, layer, "mlp", "boot")
                m = evaluate_with_bootstrap(
                    probe, X_test, y_test, device=device, bootstrap_seed=bseed
                )
                mlp_probs_test = get_test_preds(probe, X_test, device=device)
                results.append({"model": model_key, "arch": "mlp", "layer": layer,
                                "seed": seed, "params": hidden_dim * 256 + 256 + 256 + 1,
                                "val_f1_macro": round(val_f1, 4),
                                **{f"test_{k}": round(v, 4) for k, v in m.items()}})

                # Cache for paired bootstrap
                preds_cache[(seed, layer)] = {
                    "y_test": y_test.copy(),
                    "linear": linear_probs_test,
                    "mlp": mlp_probs_test,
                }

                # C. Shuffled-label control (linear)
                ctrl_rng = np.random.RandomState(seed)
                y_shuffled_train = y_train.copy()
                ctrl_rng.shuffle(y_shuffled_train)
                y_shuffled_val = y_val.copy()
                ctrl_rng.shuffle(y_shuffled_val)
                tseed = seed_from(seed, layer, "shuffled")
                probe = nn.Linear(hidden_dim, 1)
                probe, val_f1 = train_probe(
                    probe,
                    X_train,
                    y_shuffled_train,
                    X_val,
                    y_shuffled_val,
                    device=device,
                    seed=tseed,
                )
                bseed = seed_from(seed, layer, "shuffled", "boot")
                m = evaluate_with_bootstrap(
                    probe, X_test, y_test, device=device, bootstrap_seed=bseed
                )
                results.append({"model": model_key, "arch": "shuffled_control", "layer": layer,
                                "seed": seed, "params": hidden_dim + 1,
                                "val_f1_macro": round(val_f1, 4),
                                **{f"test_{k}": round(v, 4) for k, v in m.items()}})

            # D. Multi-layer concat (all specified layers)
            X_concat = np.concatenate([f["hidden_last"][:, lyr, :] for lyr in layers], axis=1)
            X_ct, X_cv, X_ctest = X_concat[train_idx], X_concat[val_idx], X_concat[test_idx]
            tseed = seed_from(seed, "concat")
            probe = MultiLayerConcatProbe(hidden_dim, len(layers))
            probe, val_f1 = train_probe(
                probe, X_ct, y_train, X_cv, y_val, device=device, seed=tseed
            )
            bseed = seed_from(seed, "concat")
            m = evaluate_with_bootstrap(
                probe, X_ctest, y_test, device=device, bootstrap_seed=bseed
            )
            results.append({
                "model": model_key,
                "arch": "multi_layer_concat",
                "layer": "/".join(map(str, layers)),
                "seed": seed, "params": hidden_dim * len(layers) + 1,
                "val_f1_macro": round(val_f1, 4),
                **{f"test_{k}": round(v, 4) for k, v in m.items()},
            })

    # Extra shuffled control seeds for robust selectivity estimate
    with h5py.File(h5_path, "r") as f:
        for seed in SHUFFLED_EXTRA_SEEDS:
            train_idx, val_idx, test_idx = stratified_split(categories, labels, seed=seed)
            y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]

            for layer in layers:
                X_single = f["hidden_last"][:, layer, :]
                X_train = X_single[train_idx]
                X_val_data = X_single[val_idx]
                X_test = X_single[test_idx]

                ctrl_rng = np.random.RandomState(seed)
                y_shuffled_train = y_train.copy()
                ctrl_rng.shuffle(y_shuffled_train)
                y_shuffled_val = y_val.copy()
                ctrl_rng.shuffle(y_shuffled_val)
                tseed = seed_from(seed, layer, "shuffled_extra")
                probe = nn.Linear(hidden_dim, 1)
                probe, val_f1 = train_probe(
                    probe,
                    X_train,
                    y_shuffled_train,
                    X_val_data,
                    y_shuffled_val,
                    device=device,
                    seed=tseed,
                )
                bseed = seed_from(seed, layer, "shuffled_extra", "boot")
                m = evaluate_with_bootstrap(
                    probe, X_test, y_test, device=device, bootstrap_seed=bseed
                )
                results.append({"model": model_key, "arch": "shuffled_control", "layer": layer,
                                "seed": seed, "params": hidden_dim + 1,
                                "val_f1_macro": round(val_f1, 4),
                                **{f"test_{k}": round(v, 4) for k, v in m.items()}})

        console.print(
            f"  [green]Added {len(SHUFFLED_EXTRA_SEEDS)} extra shuffled control seeds[/green]"
        )

    # Write CSV
    fieldnames = list(results[0].keys())
    with open(out, "w", newline="") as csvf:
        writer = csv.DictWriter(csvf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Print summary table
    from collections import defaultdict

    # Get actual test set size from first result's split
    _, _, test_idx_info = stratified_split(categories, labels, seed=SEEDS[0])
    n_test_samples = len(test_idx_info)
    n_test_no_tool = int((labels[test_idx_info] == 0).sum())

    table = Table(
        title=(
            f"Architecture Comparison: {model_key} "
            f"(test n={n_test_samples}, n_no_tool={n_test_no_tool})"
        )
    )
    table.add_column("Arch")
    table.add_column("Layer")
    table.add_column("F1 macro (mean±std)")
    table.add_column("F1 tool")
    table.add_column("F1 no_tool")
    table.add_column("AUC")
    table.add_column("Seeds")
    table.add_column("Params")

    grouped = defaultdict(list)
    for r in results:
        key = (r["arch"], str(r["layer"]))
        grouped[key].append(r)

    for (arch, layer), rows in sorted(grouped.items()):
        f1_macros = [r["test_f1_macro"] for r in rows]
        f1_tools = [r["test_f1"] for r in rows]
        f1_no_tools = [r["test_f1_no_tool"] for r in rows]
        aucs = [r["test_roc_auc"] for r in rows]
        params = rows[0]["params"]

        style = "dim" if arch == "shuffled_control" else ""
        table.add_row(
            arch, layer,
            f"{np.mean(f1_macros):.3f}±{np.std(f1_macros):.3f}",
            f"{np.mean(f1_tools):.3f}±{np.std(f1_tools):.3f}",
            f"{np.mean(f1_no_tools):.3f}±{np.std(f1_no_tools):.3f}",
            f"{np.mean(aucs):.3f}±{np.std(aucs):.3f}",
            str(len(rows)),
            str(params),
            style=style,
        )

    console.print(table)

    # ─── Statistical tests ───────────────────────────────────────────────────
    console.print("\n[bold]Statistical Tests[/bold]")

    # 1. Selectivity (Hewitt & Liang 2019): real F1 − shuffled F1
    #
    # The best layer is selected via argmax mean(val_f1) across seeds. To
    # avoid a subtle leak (same seeds' val splits inform both layer choice
    # AND the test-selectivity CI), we use leave-one-seed-out cross-validated
    # selection: for each held-out test seed s, the val-optimal layer is
    # picked from val F1 of seeds s' ≠ s. Test selectivity for seed s is
    # then computed at that layer. The headline number is the mean across
    # held-out seeds. We also keep the global val-optimal number for
    # comparison and dump per-layer selectivity for full
    # transparency.

    layer_val_means = {}  # layer -> mean val F1 across all seeds (linear)
    layer_val_per_seed: dict[int, dict[int, float]] = {}  # layer -> {seed: val F1}
    for layer in layers:
        per_seed = {}
        for r in results:
            if r["arch"] == "linear" and r["layer"] == layer:
                per_seed[r["seed"]] = float(r.get("val_f1_macro", 0.0))
        if per_seed:
            layer_val_means[layer] = float(np.mean(list(per_seed.values())))
            layer_val_per_seed[layer] = per_seed

    if layer_val_means:
        global_best_layer_int = max(layer_val_means, key=layer_val_means.get)
    else:
        global_best_layer_int = layers[-1]
    global_best_layer = str(global_best_layer_int)
    console.print(
        f"  Global val-optimal layer (all 3 seeds): {global_best_layer}  "
        f"(val F1 per layer: {{"
        f"{', '.join(f'{lyr}: {v:.3f}' for lyr, v in sorted(layer_val_means.items()))}"
        f"}})"
    )

    # Per-layer selectivity table (analysis transparency — the user can see
    # the selectivity is not a fluke of the layer choice).
    console.print("  [dim]Per-layer selectivity (real macro F1 − shuffled macro F1):[/dim]")
    for layer in layers:
        ls = [r["test_f1_macro"] for r in results if r["arch"] == "linear" and r["layer"] == layer]
        ss = [
            r["test_f1_macro"]
            for r in results
            if r["arch"] == "shuffled_control" and r["layer"] == layer
        ]
        if ls and ss:
            console.print(
                f"    layer {layer}: real {np.mean(ls):.4f} ± {np.std(ls):.4f}, "
                f"shuffled {np.mean(ss):.4f} ± {np.std(ss):.4f}, "
                f"selectivity = {np.mean(ls) - np.mean(ss):.4f}"
            )

    # Leave-one-seed-out (LOSO) val-optimal layer + per-seed selectivity.
    loso_records = []
    for held_out_seed in SEEDS:
        # For each layer, compute mean val F1 over seeds ≠ held_out_seed.
        scored = {}
        for layer in layers:
            ps = layer_val_per_seed.get(layer, {})
            others = [v for s, v in ps.items() if s != held_out_seed]
            if others:
                scored[layer] = float(np.mean(others))
        if not scored:
            continue
        chosen_layer = max(scored, key=scored.get)
        # Pick the held-out seed's test F1 at the chosen layer.
        real_test = [r["test_f1_macro"] for r in results
                     if r["arch"] == "linear" and r["layer"] == chosen_layer
                     and r["seed"] == held_out_seed]
        shuf_test = [r["test_f1_macro"] for r in results
                     if r["arch"] == "shuffled_control" and r["layer"] == chosen_layer
                     and r["seed"] == held_out_seed]
        if real_test and shuf_test:
            loso_records.append({
                "held_out_seed": held_out_seed,
                "chosen_layer": chosen_layer,
                "real_f1": real_test[0],
                "shuffled_f1": shuf_test[0],
                "selectivity": real_test[0] - shuf_test[0],
            })

    if loso_records:
        sels = [r["selectivity"] for r in loso_records]
        console.print(
            f"  [bold]LOSO selectivity (cross-validated layer choice):[/bold] "
            f"{np.mean(sels):.4f} ± {np.std(sels):.4f}  (n={len(sels)})"
        )
        for r in loso_records:
            console.print(
                f"    seed={r['held_out_seed']}, layer chosen on others={r['chosen_layer']}: "
                f"real {r['real_f1']:.4f} − shuffled {r['shuffled_f1']:.4f} = "
                f"{r['selectivity']:.4f}"
            )

    # Headline number for back-compat: selectivity at global val-optimal layer.
    best_layer_int = global_best_layer_int
    best_layer = global_best_layer
    linear_f1s = [
        r["test_f1_macro"]
        for r in results
        if r["arch"] == "linear" and str(r["layer"]) == best_layer
    ]
    shuffled_f1s = [
        r["test_f1_macro"]
        for r in results
        if r["arch"] == "shuffled_control" and str(r["layer"]) == best_layer
    ]
    selectivity = np.mean(linear_f1s) - np.mean(shuffled_f1s)
    console.print(
        f"  [dim]Backward-comp selectivity at global val-optimal layer "
        f"{best_layer} (NOT cross-validated): {selectivity:.4f} "
        f"(n={len(linear_f1s)} seeds)[/dim]"
    )

    # Shuffled AUC (should be ~0.50)
    shuffled_aucs = [
        r["test_roc_auc"]
        for r in results
        if r["arch"] == "shuffled_control" and str(r["layer"]) == best_layer
    ]
    console.print(
        f"    Shuffled AUC:      {np.mean(shuffled_aucs):.4f} ± {np.std(shuffled_aucs):.4f}"
    )

    # 2. Bootstrap p-value: linear vs shuffled (is selectivity significant?)
    rng = np.random.RandomState(42)
    all_scores = linear_f1s + shuffled_f1s
    n_real = len(linear_f1s)
    observed_diff = np.mean(linear_f1s) - np.mean(shuffled_f1s)
    n_permutations = 10000
    count_ge = 0
    for _ in range(n_permutations):
        perm = rng.permutation(len(all_scores))
        perm_diff = np.mean([all_scores[i] for i in perm[:n_real]]) - np.mean(
            [all_scores[i] for i in perm[n_real:]]
        )
        if perm_diff >= observed_diff:
            count_ge += 1
    p_selectivity = (count_ge + 1) / (n_permutations + 1)
    console.print(
        f"    Permutation p-value (real > shuffled): [green]p={p_selectivity:.4f}[/green]"
    )

    # 3. Paired test: linear vs MLP — per-sample paired bootstrap.
    # Replaces the prior (seed × layer) Wilcoxon (n=9), which violated i.i.d.
    # because the test split is shared across layers within a fixed seed.
    # The paired bootstrap operates on the actual test predictions: for each
    # resample of the 522-sample test set, compute Δ F1_macro (linear − MLP)
    # using the same indices for both models.
    console.print("\n  Linear vs MLP (per-sample paired bootstrap):")

    # Best layer first — most informative since selectivity is also reported there.
    if (SEEDS[0], best_layer_int) in preds_cache:
        deltas_pooled = []
        for seed in SEEDS:
            cache = preds_cache.get((seed, best_layer_int))
            if cache is None:
                continue
            d = paired_bootstrap_delta_f1(
                cache["linear"], cache["mlp"], cache["y_test"],
                n_bootstrap=10000, seed=seed_from(seed, best_layer_int, "pairboot"),
            )
            deltas_pooled.append(d)
            console.print(
                f"    seed={seed} layer={best_layer_int}: "
                f"Δ obs={d['observed']:+.4f}  "
                f"95% CI [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]  "
                f"p={d['p_value_two_sided']:.4f}"
            )
        # Pooled across seeds at best layer: report the median across seeds
        if deltas_pooled:
            obs_vals = [d["observed"] for d in deltas_pooled]
            ci_los = [d["ci_lo"] for d in deltas_pooled]
            ci_his = [d["ci_hi"] for d in deltas_pooled]
            sign_consistent = all(d["ci_lo"] <= 0 <= d["ci_hi"] for d in deltas_pooled)
            console.print(
                f"    [bold]Best layer {best_layer_int} pooled[/bold]: "
                f"median Δ={np.median(obs_vals):+.4f}, "
                f"min CI lo={min(ci_los):+.4f}, max CI hi={max(ci_his):+.4f}  "
                f"({'all CIs cover 0' if sign_consistent else 'some CI excludes 0'})"
            )
            if sign_consistent:
                console.print(
                    "    → No significant linear-vs-MLP difference at best layer "
                    "(95% CIs cover 0)."
                )

    # Aggregate-across-(seed,layer) test as a sanity check (Wilcoxon, kept for
    # backward comparison with prior reports — but flagged as non-i.i.d.).
    linear_paired = []
    mlp_paired = []
    for seed in SEEDS:
        for layer in layers:
            lr = [
                r["test_f1_macro"]
                for r in results
                if r["arch"] == "linear" and r["seed"] == seed and r["layer"] == layer
            ]
            mr = [
                r["test_f1_macro"]
                for r in results
                if r["arch"] == "mlp" and r["seed"] == seed and r["layer"] == layer
            ]
            if lr and mr:
                linear_paired.append(lr[0])
                mlp_paired.append(mr[0])
    if len(linear_paired) >= 6:
        _, p_wilcoxon = wilcoxon(linear_paired, mlp_paired)
        console.print(
            f"\n  [dim]Wilcoxon (n={len(linear_paired)} pairs, non-i.i.d. "
            f"— kept for backward comparison): "
            f"Δ={np.mean(linear_paired) - np.mean(mlp_paired):+.4f}, p={p_wilcoxon:.4f}[/dim]"
        )

    console.print(f"\n[green]Saved {len(results)} rows to {out}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Compare probe architectures")
    parser.add_argument("--h5", required=True)
    parser.add_argument("--layers", nargs="+", type=int, required=True, help="Top layers to test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    set_deterministic_seed(42)

    run(args.h5, args.layers, args.output, args.device)


if __name__ == "__main__":
    main()
