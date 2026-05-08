"""Comprehensive probe robustness evaluation.

Runs:
  1. k-fold CV at best layers
  2. Cross-template transfer
  3. Live-only evaluation
  4. Per-category breakdown
  5. Group-level split by function schema (no schema overlap between train/test)
  6. Layer 0 positional decomposition (control)

Usage:
    python scripts/probe_robustness.py --device cuda
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from src.data.splits import group_split, stratified_split
from src.training.determinism import seed_from, set_deterministic_seed

console = Console()

BFCL_DATA = Path("data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")
CATEGORIES = [
    "simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance",
]
LIVE_CATS = [c for c in CATEGORIES if c.startswith("live_")]


def train_and_predict(
    X_train, y_train, X_val, y_val, X_test, dim, device, epochs=50, patience=5, seed=42
):
    """Train a linear probe and return test predictions (probs)."""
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
    return probs


def compute_all_metrics(y, probs, threshold=0.5):
    """Compute comprehensive metrics from labels and probabilities."""
    preds = (probs > threshold).astype(int)
    m = {
        "f1_tool": f1_score(y, preds, zero_division=0),
        "f1_no_tool": f1_score(y, preds, pos_label=0, zero_division=0),
        "f1_macro": f1_score(y, preds, average="macro", zero_division=0),
        "recall_no_tool": recall_score(y, preds, pos_label=0, zero_division=0),
        "precision_no_tool": precision_score(y, preds, pos_label=0, zero_division=0),
        "n_samples": len(y),
        "n_no_tool": int((y == 0).sum()),
        "n_tool": int((y == 1).sum()),
    }
    try:
        m["roc_auc"] = roc_auc_score(y, probs)
    except ValueError:
        m["roc_auc"] = 0.0
    return m


def _canonical_fn_signature(fn: dict) -> str:
    """Stable signature for a function schema: name + canonical params JSON.

    Names alone collide for distinct schemas that happen to share a name (e.g.
    overloaded BFCL helpers). Including parameters via sort_keys=True canonicalises
    nested dicts so equivalent schemas hash to the same group regardless of source
    ordering, while genuinely different schemas (different params, types, required
    lists) get distinct hashes.
    """
    name = fn.get("name", "")
    params = fn.get("parameters", {})
    return name + "::" + json.dumps(params, sort_keys=True, ensure_ascii=False)


def load_function_groups(bfcl_dir: Path) -> dict[str, str]:
    """Load BFCL data and return {sample_id: function_group_hash}.

    Hash is computed over the *canonical* (name + params) signature of every
    function in the sample's tool list, then sorted and joined. This catches
    schema-level overlap that pure-name hashing missed.
    """
    groups = {}
    for category in CATEGORIES:
        path = bfcl_dir / f"BFCL_v4_{category}.json"
        if not path.exists():
            continue
        with open(path) as f:
            entries = [json.loads(line) for line in f if line.strip()]
        for entry in entries:
            fns = entry.get("function", [])
            sigs = sorted(_canonical_fn_signature(fn) for fn in fns)
            group_hash = hashlib.md5("|".join(sigs).encode("utf-8")).hexdigest()[:12]
            groups[entry["id"]] = group_hash
    return groups


# ─── TEST 1: k-fold CV ───────────────────────────────────────────────────────

def test_kfold(h5_path, layer, device, n_folds=5):
    """k-fold cross-validation at a given layer."""
    console.print(f"\n[bold]TEST 1: {n_folds}-Fold CV (layer {layer})[/bold]")

    with h5py.File(h5_path, "r") as f:
        hidden_dim = f.attrs["hidden_dim"]
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        X = f["hidden_last"][:, layer, :]

    strat_key = np.array([f"{c}_{lab}" for c, lab in zip(cats, labels)])
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_metrics = []
    for fold_i, (train_val_idx, test_idx) in enumerate(skf.split(X, strat_key)):
        # Stratified inner split: train_val into train and val (80/20)
        strat_key_tv = strat_key[train_val_idx]
        inner_sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42 + fold_i)
        train_local, val_local = next(inner_sss.split(np.zeros(len(train_val_idx)), strat_key_tv))
        train_idx = train_val_idx[train_local]
        val_idx = train_val_idx[val_local]

        tseed = seed_from("kfold", layer, fold_i)
        probs = train_and_predict(
            X[train_idx], labels[train_idx],
            X[val_idx], labels[val_idx],
            X[test_idx], hidden_dim, device, seed=tseed,
        )
        m = compute_all_metrics(labels[test_idx], probs)
        fold_metrics.append(m)
        console.print(
            f"  Fold {fold_i+1} (n={m['n_samples']}, n_no_tool={m['n_no_tool']}): "
            f"F1_macro={m['f1_macro']:.4f}  F1_tool={m['f1_tool']:.4f}  "
            f"F1_no_tool={m['f1_no_tool']:.4f}  recall_no_tool={m['recall_no_tool']:.4f}  "
            f"AUC={m['roc_auc']:.4f}"
        )

    # Summary
    for key in ["f1_tool", "f1_no_tool", "f1_macro", "recall_no_tool", "roc_auc"]:
        vals = [m[key] for m in fold_metrics]
        console.print(f"  [green]{key}: {np.mean(vals):.4f} ± {np.std(vals):.4f}[/green]")

    return fold_metrics


# ─── TEST 1b: GroupKFold CV (no tool-schema overlap across folds) ───────────

def test_group_kfold(h5_path, layer, device, n_folds=5):
    """k-fold CV with grouping by tool schema, so no schema appears in both
    train and test of the same fold. Stronger generalization test than
    stratified k-fold (which can share function groups across folds).
    """
    console.print(f"\n[bold]TEST 1b: GroupKFold CV by tool schema (layer {layer})[/bold]")

    with h5py.File(h5_path, "r") as f:
        hidden_dim = f.attrs["hidden_dim"]
        labels = f["label_irrelevance"][:].astype(int)
        sample_ids = f["sample_ids"][:].astype(str)
        X = f["hidden_last"][:, layer, :]

    fn_groups_map = load_function_groups(BFCL_DATA)
    groups = np.array([fn_groups_map.get(sid, f"unknown_{i}") for i, sid in enumerate(sample_ids)])

    n_groups = len(set(groups))
    n_folds_eff = min(n_folds, n_groups)
    if n_folds_eff < 2:
        console.print(f"  [red]Too few groups ({n_groups}) for GroupKFold. Skipping.[/red]")
        return []

    gkf = GroupKFold(n_splits=n_folds_eff)
    fold_metrics = []

    for fold_i, (train_val_idx, test_idx) in enumerate(gkf.split(X, labels, groups=groups)):
        # Inner train/val split — also group-aware so val is from train-only schemas.
        # We carve val out by holding back ~20% of the train groups.
        rng = np.random.RandomState(42 + fold_i)
        train_groups_arr = np.array(sorted(set(groups[train_val_idx])))
        rng.shuffle(train_groups_arr)
        n_val_groups = max(1, int(len(train_groups_arr) * 0.2))
        val_group_set = set(train_groups_arr[:n_val_groups])
        val_mask = np.array([g in val_group_set for g in groups[train_val_idx]])
        val_local = train_val_idx[val_mask]
        train_local = train_val_idx[~val_mask]

        # Sanity: empty val/train guard
        if len(val_local) == 0 or len(train_local) == 0:
            console.print(f"  [yellow]Fold {fold_i+1}: degenerate split, skipping[/yellow]")
            continue
        # Sanity: at least one positive and one negative in each split
        if labels[val_local].sum() == 0 or labels[val_local].sum() == len(val_local):
            console.print(f"  [yellow]Fold {fold_i+1}: val set is single-class, skipping[/yellow]")
            continue

        tseed = seed_from("group_kfold", layer, fold_i)
        probs = train_and_predict(
            X[train_local], labels[train_local],
            X[val_local], labels[val_local],
            X[test_idx], hidden_dim, device, seed=tseed,
        )
        m = compute_all_metrics(labels[test_idx], probs)

        # Verify no group leakage
        train_groups = set(groups[train_local])
        test_groups = set(groups[test_idx])
        leak = train_groups & test_groups
        m["train_test_group_overlap"] = len(leak)

        fold_metrics.append(m)
        console.print(
            f"  Fold {fold_i+1} (n={m['n_samples']}, n_no_tool={m['n_no_tool']}, "
            f"train_test_group_overlap={len(leak)}): "
            f"F1_macro={m['f1_macro']:.4f}  F1_no_tool={m['f1_no_tool']:.4f}  "
            f"recall_no_tool={m['recall_no_tool']:.4f}  AUC={m['roc_auc']:.4f}"
        )

    if not fold_metrics:
        return []

    for key in ["f1_tool", "f1_no_tool", "f1_macro", "recall_no_tool", "roc_auc"]:
        vals = [m[key] for m in fold_metrics]
        console.print(f"  [green]{key}: {np.mean(vals):.4f} ± {np.std(vals):.4f}[/green]")

    return fold_metrics


# ─── TEST 2: Cross-template transfer ─────────────────────────────────────────

def test_cross_template(layer, device, model_prefix="qwen2.5-3b"):
    """Train on one template, test on the other."""
    console.print(f"\n[bold]TEST 2: Cross-Template Transfer ({model_prefix}, layer {layer})[/bold]")

    h5_native = f"data/hidden_states/{model_prefix}-native/bfcl_v4.h5"
    h5_sysprompt = f"data/hidden_states/{model_prefix}-sysprompt/bfcl_v4.h5"

    with h5py.File(h5_native, "r") as fn, h5py.File(h5_sysprompt, "r") as fs:
        hidden_dim = fn.attrs["hidden_dim"]
        cats = fn["categories"][:].astype(str)
        labels = fn["label_irrelevance"][:].astype(int)
        # Sample-id identity check: stratified_split is computed on `cats`/`labels`
        # from the native h5, then applied to BOTH native and sysprompt index
        # spaces. If the two h5 files store samples in different orders, the
        # split applied to sysprompt would mix categories/labels — silently
        # corrupting the cross-template comparison.
        sample_ids_nat = fn["sample_ids"][:].astype(str)
        sample_ids_sys = fs["sample_ids"][:].astype(str)
        cats_sys = fs["categories"][:].astype(str)
        labels_sys = fs["label_irrelevance"][:].astype(int)
        if not np.array_equal(sample_ids_nat, sample_ids_sys):
            raise RuntimeError(
                f"Sample-id ordering differs between {h5_native} and "
                f"{h5_sysprompt}. The stratified_split derived from native "
                f"would not align with sysprompt rows. Re-extract one of "
                f"the H5 files with the same BFCL data ordering."
            )
        if not np.array_equal(cats, cats_sys) or not np.array_equal(labels, labels_sys):
            raise RuntimeError(
                "Categories or labels differ between native and sysprompt h5; "
                "cross-template comparison would not be apples-to-apples."
            )
        X_nat = fn["hidden_last"][:, layer, :]
        X_sys = fs["hidden_last"][:, layer, :]

    results = {}
    for seed in [42, 1337, 2024]:
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)

        for train_name, X_tr_src, test_name, X_te_src in [
            ("native", X_nat, "native", X_nat),
            ("native", X_nat, "sysprompt", X_sys),
            ("sysprompt", X_sys, "native", X_nat),
            ("sysprompt", X_sys, "sysprompt", X_sys),
        ]:
            tseed = seed_from("cross_tmpl", seed, train_name, test_name)
            probs = train_and_predict(
                X_tr_src[train_idx], labels[train_idx],
                X_tr_src[val_idx], labels[val_idx],
                X_te_src[test_idx], hidden_dim, device, seed=tseed,
            )
            m = compute_all_metrics(labels[test_idx], probs)
            key = f"{train_name}→{test_name}"
            results.setdefault(key, []).append(m)

    table = Table(title="Cross-Template Transfer (Qwen, 3 seeds)")
    table.add_column("Train → Test")
    table.add_column("F1 macro")
    table.add_column("F1 tool")
    table.add_column("F1 no_tool")
    table.add_column("recall no_tool")
    table.add_column("AUC")

    for key, ms in sorted(results.items()):
        f1m = np.mean([m["f1_macro"] for m in ms])
        f1t = np.mean([m["f1_tool"] for m in ms])
        f1n = np.mean([m["f1_no_tool"] for m in ms])
        rcl = np.mean([m["recall_no_tool"] for m in ms])
        auc = np.mean([m["roc_auc"] for m in ms])
        table.add_row(key, f"{f1m:.4f}", f"{f1t:.4f}", f"{f1n:.4f}", f"{rcl:.4f}", f"{auc:.4f}")

    console.print(table)

    # H3: Fair template invariance comparison using recall_no_tool for both
    console.print("\n  [bold]Template Invariance (fair comparison, recall_no_tool):[/bold]")
    gen_recall_native = 0.633  # Qwen native generation irrelevance refusal rate
    gen_recall_sysprompt = 0.846
    gen_drop = gen_recall_sysprompt - gen_recall_native  # 21.3pp
    probe_recall_nn = np.mean([m["recall_no_tool"] for m in results.get("native→native", [])])
    probe_recall_ns = np.mean([m["recall_no_tool"] for m in results.get("native→sysprompt", [])])
    probe_recall_sn = np.mean([m["recall_no_tool"] for m in results.get("sysprompt→native", [])])
    probe_recall_ss = np.mean([m["recall_no_tool"] for m in results.get("sysprompt→sysprompt", [])])
    probe_drop_ns = probe_recall_nn - probe_recall_ns
    probe_drop_sn = probe_recall_ss - probe_recall_sn
    worst_probe_drop = max(abs(probe_drop_ns), abs(probe_drop_sn))
    ratio = abs(gen_drop) / max(worst_probe_drop, 0.001)
    console.print(f"    Generation recall_no_tool drop (sysprompt→native): {gen_drop:+.3f}")
    console.print(f"    Probe recall_no_tool drop (native→sysprompt): {probe_drop_ns:+.4f}")
    console.print(f"    Probe recall_no_tool drop (sysprompt→native): {probe_drop_sn:+.4f}")
    console.print(f"    Worst-case probe drop: {worst_probe_drop:.4f}")
    console.print(f"    Ratio (gen/probe): [green]{ratio:.1f}×[/green] more template-invariant")

    return results


# ─── TEST 3: Live-only evaluation ────────────────────────────────────────────

def test_live_only(h5_path, layer, device):
    """Evaluate probe on live categories only."""
    console.print(f"\n[bold]TEST 3: Live-Only Evaluation (layer {layer})[/bold]")

    with h5py.File(h5_path, "r") as f:
        hidden_dim = f.attrs["hidden_dim"]
        model_key = f.attrs["model_key"]
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        X = f["hidden_last"][:, layer, :]

    live_mask = np.array([c.startswith("live_") for c in cats])

    results_all = []
    results_live = []

    for seed in [42, 1337, 2024]:
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)

        tseed = seed_from("live_only", seed, layer)
        probs = train_and_predict(
            X[train_idx], labels[train_idx],
            X[val_idx], labels[val_idx],
            X[test_idx], hidden_dim, device, seed=tseed,
        )

        # All test
        m_all = compute_all_metrics(labels[test_idx], probs)
        results_all.append(m_all)

        # Live-only test subset
        live_test_mask = live_mask[test_idx]
        m_live = compute_all_metrics(labels[test_idx][live_test_mask], probs[live_test_mask])
        results_live.append(m_live)

    table = Table(title=f"Live vs All: {model_key}")
    table.add_column("Subset")
    table.add_column("n (test)")
    table.add_column("n_no_tool")
    table.add_column("F1 macro")
    table.add_column("F1 tool")
    table.add_column("F1 no_tool")
    table.add_column("recall no_tool")
    table.add_column("AUC")

    for name, res in [("All categories", results_all), ("Live-only", results_live)]:
        f1m = np.mean([m["f1_macro"] for m in res])
        f1t = np.mean([m["f1_tool"] for m in res])
        f1n = np.mean([m["f1_no_tool"] for m in res])
        rcl = np.mean([m["recall_no_tool"] for m in res])
        auc = np.mean([m["roc_auc"] for m in res])
        n_samp = res[0]["n_samples"]
        n_nt = res[0]["n_no_tool"]
        table.add_row(
            name,
            str(n_samp),
            str(n_nt),
            f"{f1m:.4f}",
            f"{f1t:.4f}",
            f"{f1n:.4f}",
            f"{rcl:.4f}",
            f"{auc:.4f}",
        )

    console.print(table)
    return results_all, results_live


# ─── TEST 4: Per-category breakdown ──────────────────────────────────────────

def test_per_category(h5_path, layer, device):
    """Per-category probe accuracy."""
    console.print(f"\n[bold]TEST 4: Per-Category Breakdown (layer {layer})[/bold]")

    with h5py.File(h5_path, "r") as f:
        hidden_dim = f.attrs["hidden_dim"]
        model_key = f.attrs["model_key"]
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        X = f["hidden_last"][:, layer, :]

    # Aggregate across 3 seeds
    cat_results = defaultdict(lambda: {"correct": 0, "total": 0, "errors": []})

    for seed in [42, 1337, 2024]:
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)
        tseed = seed_from("per_cat", seed, layer)
        probs = train_and_predict(
            X[train_idx], labels[train_idx],
            X[val_idx], labels[val_idx],
            X[test_idx], hidden_dim, device, seed=tseed,
        )
        preds = (probs > 0.5).astype(int)
        y_test = labels[test_idx]
        cats_test = cats[test_idx]

        for cat in sorted(set(cats_test)):
            mask = cats_test == cat
            correct = (y_test[mask] == preds[mask]).sum()
            cat_results[cat]["correct"] += correct
            cat_results[cat]["total"] += mask.sum()

    table = Table(title=f"Per-Category Accuracy: {model_key} (3 seeds pooled)")
    table.add_column("Category")
    table.add_column("N (pooled)")
    table.add_column("Accuracy")
    table.add_column("Label")

    for cat in sorted(cat_results.keys()):
        r = cat_results[cat]
        acc = r["correct"] / r["total"]
        lbl = "no_tool" if "irrelevance" in cat else "tool_needed"
        style = "yellow" if acc < 0.9 else ""
        table.add_row(cat, str(r["total"]), f"{acc:.3f}", lbl, style=style)

    console.print(table)
    return cat_results


# ─── TEST 5: Group-level split ────────────────────────────────────────────────

def test_group_split(h5_path, layer, device):
    """Compare standard stratified split vs function-group split."""
    console.print(f"\n[bold]TEST 5: Group-Level Split (layer {layer})[/bold]")

    with h5py.File(h5_path, "r") as f:
        hidden_dim = f.attrs["hidden_dim"]
        model_key = f.attrs["model_key"]
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        sample_ids = f["sample_ids"][:].astype(str)
        X = f["hidden_last"][:, layer, :]

    # Load function groups from BFCL
    fn_groups = load_function_groups(BFCL_DATA)
    groups = np.array([fn_groups.get(sid, f"unknown_{i}") for i, sid in enumerate(sample_ids)])

    n_unique_groups = len(set(groups))
    console.print(f"  Unique function groups: {n_unique_groups}")

    results_standard = []
    results_group = []

    for seed in [42, 1337, 2024]:
        # Standard stratified split
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)
        tseed = seed_from("group_std", seed, layer)
        probs = train_and_predict(
            X[train_idx], labels[train_idx],
            X[val_idx], labels[val_idx],
            X[test_idx], hidden_dim, device, seed=tseed,
        )
        m = compute_all_metrics(labels[test_idx], probs)
        results_standard.append(m)

        # Group split — no function schema overlap between train/test
        try:
            tr_idx, va_idx, te_idx = group_split(groups, labels, seed=seed)
            tseed = seed_from("group_grp", seed, layer)
            probs_g = train_and_predict(
                X[tr_idx], labels[tr_idx],
                X[va_idx], labels[va_idx],
                X[te_idx], hidden_dim, device, seed=tseed,
            )
            m_g = compute_all_metrics(labels[te_idx], probs_g)
            results_group.append(m_g)
        except ValueError as e:
            console.print(f"  [red]Group split failed for seed {seed}: {e}[/red]")

    table = Table(title=f"Standard vs Group Split: {model_key}")
    table.add_column("Split")
    table.add_column("n (test)")
    table.add_column("n_no_tool")
    table.add_column("F1 macro")
    table.add_column("F1 tool")
    table.add_column("F1 no_tool")
    table.add_column("AUC")

    for name, res in [
        ("Standard (stratified)", results_standard),
        ("Group (no fn overlap)", results_group),
    ]:
        if not res:
            table.add_row(name, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A")
            continue
        f1m = np.mean([m["f1_macro"] for m in res])
        f1t = np.mean([m["f1_tool"] for m in res])
        f1n = np.mean([m["f1_no_tool"] for m in res])
        auc = np.mean([m["roc_auc"] for m in res])
        n_samp = res[0]["n_samples"]
        n_nt = res[0]["n_no_tool"]
        table.add_row(
            name,
            str(n_samp),
            str(n_nt),
            f"{f1m:.4f}",
            f"{f1t:.4f}",
            f"{f1n:.4f}",
            f"{auc:.4f}",
        )

    console.print(table)

    # Check group overlap in standard split
    train_idx, _, test_idx = stratified_split(cats, labels, seed=42)
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups & test_groups
    console.print(
        f"  Standard split group overlap: {len(overlap)}/{len(test_groups)} test groups "
        f"also in train ({len(overlap)/len(test_groups)*100:.0f}%)"
    )

    return results_standard, results_group


# ─── TEST 6: Layer 0 decomposition ───────────────────────────────────────────

def test_layer0_decomposition(h5_path, device):
    """Analyze what layer 0 hidden states are learning."""
    console.print("\n[bold]TEST 6: Layer 0 Decomposition[/bold]")

    with h5py.File(h5_path, "r") as f:
        hidden_dim = f.attrs["hidden_dim"]
        model_key = f.attrs["model_key"]
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        prompt_lens = f["prompt_len"][:]
        X_layer0 = f["hidden_last"][:, 0, :]
        # Also grab a mid-layer for comparison
        mid_layer = f.attrs["num_layers"] // 2
        X_mid = f["hidden_last"][:, mid_layer, :]

    train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=42)

    # 1. Probe on layer 0
    probs_l0 = train_and_predict(
        X_layer0[train_idx], labels[train_idx],
        X_layer0[val_idx], labels[val_idx],
        X_layer0[test_idx], hidden_dim, device,
        seed=seed_from("l0_decomp", "raw"),
    )
    m_l0 = compute_all_metrics(labels[test_idx], probs_l0)

    # 2. Probe on prompt length only (scalar → repeat to 2D)
    lens_feat = prompt_lens.astype(np.float32).reshape(-1, 1)
    probs_len = train_and_predict(
        lens_feat[train_idx], labels[train_idx],
        lens_feat[val_idx], labels[val_idx],
        lens_feat[test_idx], 1, device,
        seed=seed_from("l0_decomp", "len"),
    )
    m_len = compute_all_metrics(labels[test_idx], probs_len)

    # 3. Mean-subtracted layer 0 (mean from TRAIN only to avoid test leakage)
    train_mean = X_layer0[train_idx].mean(axis=0, keepdims=True)
    X_l0_centered = X_layer0 - train_mean
    probs_centered = train_and_predict(
        X_l0_centered[train_idx], labels[train_idx],
        X_l0_centered[val_idx], labels[val_idx],
        X_l0_centered[test_idx], hidden_dim, device,
        seed=seed_from("l0_decomp", "centered"),
    )
    m_centered = compute_all_metrics(labels[test_idx], probs_centered)

    # 4. Mid-layer probe for comparison
    probs_mid = train_and_predict(
        X_mid[train_idx], labels[train_idx],
        X_mid[val_idx], labels[val_idx],
        X_mid[test_idx], hidden_dim, device,
        seed=seed_from("l0_decomp", "mid"),
    )
    m_mid = compute_all_metrics(labels[test_idx], probs_mid)

    # 5. PCA analysis — how many dims needed?
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(50, hidden_dim))
    pca.fit(X_layer0[train_idx].astype(np.float32))
    cumvar = np.cumsum(pca.explained_variance_ratio_)

    table = Table(title=f"Layer 0 Decomposition: {model_key}")
    table.add_column("Input")
    table.add_column("F1 macro")
    table.add_column("F1 tool")
    table.add_column("F1 no_tool")
    table.add_column("AUC")

    for name, m in [
        ("prompt_length only", m_len),
        ("layer 0 (raw)", m_l0),
        ("layer 0 (mean-centered)", m_centered),
        (f"layer {mid_layer} (mid-model)", m_mid),
    ]:
        table.add_row(
            name,
            f"{m['f1_macro']:.4f}",
            f"{m['f1_tool']:.4f}",
            f"{m['f1_no_tool']:.4f}",
            f"{m['roc_auc']:.4f}",
        )

    console.print(table)

    console.print("\n  PCA on layer 0:")
    for k in [1, 5, 10, 20, 50]:
        if k <= len(cumvar):
            console.print(f"    {k} components: {cumvar[k-1]*100:.1f}% variance")

    return {"layer0": m_l0, "prompt_len": m_len, "centered": m_centered, "mid": m_mid}


# ─── TEST 7: Threshold sensitivity analysis ──────────────────────────────────

def test_threshold_sensitivity(h5_path, layer, device):
    """Threshold sensitivity with proper val-vs-test separation.

    Reports two distinct things:
      1. Test-F1 across a fixed threshold grid (sensitivity analysis): used to
         show how robust the probe is to threshold choice. The test-argmax of
         this curve is the best F1 *observable on test* — it is **not** a
         deployment threshold; we report it only for completeness.
      2. Val-optimal threshold + test-F1 at that threshold: this is the
         honest deployment-equivalent number. The threshold is selected per
         seed on the val split; we then evaluate on test. The mean across
         seeds is the headline.

    Reported as "post-hoc threshold sensitivity on test (analysis); val-optimal
    threshold for deployment-equivalent number".
    """
    console.print(f"\n[bold]TEST 7: Threshold Sensitivity (layer {layer})[/bold]")

    with h5py.File(h5_path, "r") as f:
        hidden_dim = f.attrs["hidden_dim"]
        model_key = f.attrs["model_key"]
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        X = f["hidden_last"][:, layer, :]

    thresholds = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]
    threshold_results = {t: [] for t in thresholds}
    # Per-seed val-optimal threshold + the test metrics it produces.
    val_optimal_per_seed: list[dict] = []

    for seed in [42, 1337, 2024]:
        train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)
        tseed = seed_from("threshold", seed, layer)
        # Train once per seed; reuse for both val-threshold-search and test eval.
        val_probs, test_probs = train_predict_val_and_test(
            X[train_idx], labels[train_idx],
            X[val_idx], labels[val_idx],
            X[test_idx], hidden_dim, device, seed=tseed,
        )
        for t in thresholds:
            m = compute_all_metrics(labels[test_idx], test_probs, threshold=t)
            threshold_results[t].append(m)
        # Pick val-optimal threshold from the same grid; evaluate on test.
        val_f1s = {t: f1_score(labels[val_idx], (val_probs > t).astype(int),
                               average="macro", zero_division=0)
                   for t in thresholds}
        best_t_val = max(val_f1s, key=val_f1s.get)
        m_test = compute_all_metrics(labels[test_idx], test_probs, threshold=best_t_val)
        val_optimal_per_seed.append({
            "seed": int(seed),
            "val_optimal_threshold": float(best_t_val),
            "val_f1_macro": round(float(val_f1s[best_t_val]), 4),
            **{f"test_{k}": round(float(v), 4) for k, v in m_test.items()},
        })

    table = Table(title=f"Threshold Sensitivity (test grid): {model_key}")
    table.add_column("Threshold")
    table.add_column("F1 macro")
    table.add_column("F1 tool")
    table.add_column("F1 no_tool")
    table.add_column("recall no_tool")
    table.add_column("precision no_tool")

    for t in thresholds:
        ms = threshold_results[t]
        f1m = np.mean([m["f1_macro"] for m in ms])
        f1t = np.mean([m["f1_tool"] for m in ms])
        f1n = np.mean([m["f1_no_tool"] for m in ms])
        rcl = np.mean([m["recall_no_tool"] for m in ms])
        prc = np.mean([m["precision_no_tool"] for m in ms])
        style = "bold" if t == 0.5 else ""
        table.add_row(
            f"{t:.2f}",
            f"{f1m:.4f}",
            f"{f1t:.4f}",
            f"{f1n:.4f}",
            f"{rcl:.4f}",
            f"{prc:.4f}",
            style=style,
        )

    console.print(table)

    # Default and test-argmax (post-hoc, for analysis only)
    default_f1 = np.mean([m["f1_macro"] for m in threshold_results[0.5]])
    console.print(f"  Default (t=0.5): F1 macro = {default_f1:.4f}")
    best_t_test = max(
        thresholds, key=lambda t: np.mean([m["f1_macro"] for m in threshold_results[t]])
    )
    best_f1_test = np.mean([m["f1_macro"] for m in threshold_results[best_t_test]])
    console.print(
        f"  [dim]Test-argmax threshold (post-hoc, NOT a deployment number): "
        f"{best_t_test:.2f} (F1 macro = {best_f1_test:.4f}, "
        f"Δ from 0.5 = {best_f1_test - default_f1:+.4f})[/dim]"
    )

    # Val-optimal threshold (deployment-equivalent, per seed → mean)
    vo_thr = np.mean([r["val_optimal_threshold"] for r in val_optimal_per_seed])
    vo_test_f1 = np.mean([r["test_f1_macro"] for r in val_optimal_per_seed])
    vo_test_f1_std = np.std([r["test_f1_macro"] for r in val_optimal_per_seed])
    console.print(
        f"  [green]Val-optimal threshold (deployment): "
        f"{vo_thr:.3f} → test F1 macro = {vo_test_f1:.4f} ± {vo_test_f1_std:.4f}[/green]"
    )
    for r in val_optimal_per_seed:
        console.print(
            f"    seed={r['seed']}: t*={r['val_optimal_threshold']:.2f} "
            f"(val F1 {r['val_f1_macro']:.4f}) → test F1 {r['test_f1_macro']:.4f}"
        )

    return {"grid": threshold_results, "val_optimal": val_optimal_per_seed}


def train_predict_val_and_test(X_tr, y_tr, X_v, y_v, X_te, dim, device, seed):
    """Same recipe as `train_and_predict` but returns (val_probs, test_probs)
    so the val split can be used for threshold selection without retraining."""
    import torch as _torch
    import torch.nn as _nn
    _torch.manual_seed(int(seed))
    model = _nn.Linear(int(dim), 1).to(device)
    opt = _torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = _torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    pw = _torch.tensor([(len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1)], device=device)
    crit = _nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt = _torch.from_numpy(X_tr).float()
    yt = _torch.from_numpy(y_tr).float().unsqueeze(1)
    from torch.utils.data import DataLoader as _DL
    from torch.utils.data import TensorDataset as _TD
    loader = _DL(_TD(Xt, yt), batch_size=64, shuffle=True)
    Xv = _torch.from_numpy(X_v).float().to(device)
    Xte = _torch.from_numpy(X_te).float().to(device)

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
        with _torch.no_grad():
            preds = (_torch.sigmoid(model(Xv)) > 0.5).cpu().numpy().ravel()
        f1 = f1_score(y_v, preds, average="macro", zero_division=0)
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
    with _torch.no_grad():
        v_probs = _torch.sigmoid(model(Xv)).cpu().numpy().ravel()
        t_probs = _torch.sigmoid(model(Xte)).cpu().numpy().ravel()
    return v_probs, t_probs


# ─── MAIN ────────────────────────────────────────────────────────────────────

def save_robustness_csv(all_results, output_dir):
    """Save all robustness results to CSV files for reproducibility."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for model_key, r in all_results.items():
        model_dir = output_dir / model_key
        model_dir.mkdir(parents=True, exist_ok=True)

        # k-fold CV results
        if "kfold" in r:
            rows = [{"fold": i, **m} for i, m in enumerate(r["kfold"])]
            _write_csv(model_dir / "kfold_cv.csv", rows)

        # Group k-fold CV (no schema overlap across folds)
        if "group_kfold" in r and r["group_kfold"]:
            rows = [{"fold": i, **m} for i, m in enumerate(r["group_kfold"])]
            _write_csv(model_dir / "group_kfold_cv.csv", rows)

        # Live-only results
        if "live_only" in r:
            res_all, res_live = r["live_only"]
            rows = []
            for i, (ma, ml) in enumerate(zip(res_all, res_live)):
                rows.append({"seed_idx": i, "subset": "all", **ma})
                rows.append({"seed_idx": i, "subset": "live_only", **ml})
            _write_csv(model_dir / "live_only.csv", rows)

        # Group split results
        if "group_split" in r:
            res_std, res_grp = r["group_split"]
            rows = []
            for i, m in enumerate(res_std):
                rows.append({"seed_idx": i, "split": "standard", **m})
            for i, m in enumerate(res_grp):
                rows.append({"seed_idx": i, "split": "group", **m})
            _write_csv(model_dir / "group_split.csv", rows)

        # Layer 0 decomposition
        if "layer0" in r:
            l0 = r["layer0"]
            rows = [{"input": k, **v} for k, v in l0.items()]
            _write_csv(model_dir / "layer0_decomposition.csv", rows)

        # Threshold sensitivity (test grid + per-seed val-optimal threshold)
        if "threshold" in r:
            payload = r["threshold"]
            grid = payload["grid"] if isinstance(payload, dict) and "grid" in payload else payload
            rows = []
            for t, ms in grid.items():
                for i, m in enumerate(ms):
                    rows.append({"threshold": t, "seed_idx": i, **m})
            _write_csv(model_dir / "threshold_sensitivity.csv", rows)
            if isinstance(payload, dict) and "val_optimal" in payload:
                _write_csv(model_dir / "threshold_val_optimal.csv", payload["val_optimal"])

    # Cross-template (saved separately)
    if "cross_template" in all_results:
        rows = []
        for direction, ms in all_results["cross_template"].items():
            for i, m in enumerate(ms):
                rows.append({"direction": direction, "seed_idx": i, **m})
        _write_csv(output_dir / "cross_template.csv", rows)

    console.print(f"\n[green]Robustness CSVs saved to {output_dir}/[/green]")


def _write_csv(path, rows):
    """Write list of dicts to CSV."""
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


DEFAULT_MODELS = {
    "llama-3.2-3b": 26,
    "qwen2.5-3b-native": 24,
}

# Known generation recall_no_tool baselines (from Phase 1 baseline evaluation)
GEN_RECALL = {
    "llama-3.2-3b": 0.637,
    "qwen2.5-3b-native": 0.633,
}

# Cross-template configs: model_prefix -> best_layer for template transfer test
CROSS_TEMPLATE_CONFIGS = {
    "qwen2.5-3b": 24,
    "qwen2.5-7b": None,  # set via --cross-template-layer
}


def main():
    parser = argparse.ArgumentParser(description="Comprehensive probe robustness evaluation")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="results/phase1/robustness",
                        help="Directory to save robustness CSV results")
    parser.add_argument("--models", nargs="*", default=None,
                        help="model_key:best_layer pairs (e.g. qwen2.5-7b-native:20). "
                             "Default: llama-3.2-3b:26 qwen2.5-3b-native:24")
    parser.add_argument("--cross-template", default=None,
                        help="Model prefix for cross-template test (e.g. qwen2.5-7b)")
    parser.add_argument("--cross-template-layer", type=int, default=None,
                        help="Best layer for cross-template model")
    args = parser.parse_args()
    set_deterministic_seed(42)
    device = args.device

    # Parse models
    if args.models:
        model_layers = {}
        for spec in args.models:
            key, layer = spec.rsplit(":", 1)
            model_layers[key] = int(layer)
    else:
        model_layers = DEFAULT_MODELS

    all_results = {}

    for model_key, best_layer in model_layers.items():
        h5 = f"data/hidden_states/{model_key}/bfcl_v4.h5"
        console.print(f"\n{'='*60}")
        console.print(f"[bold magenta]ROBUSTNESS: {model_key} (best layer {best_layer})[/bold magenta]")
        console.print(f"{'='*60}")

        r = {}
        r["kfold"] = test_kfold(h5, best_layer, device)
        r["group_kfold"] = test_group_kfold(h5, best_layer, device)
        r["live_only"] = test_live_only(h5, best_layer, device)
        r["per_category"] = test_per_category(h5, best_layer, device)
        r["group_split"] = test_group_split(h5, best_layer, device)
        r["layer0"] = test_layer0_decomposition(h5, device)
        r["threshold"] = test_threshold_sensitivity(h5, best_layer, device)
        all_results[model_key] = r

    # Cross-template transfer
    ct_prefix = args.cross_template or "qwen2.5-3b"
    ct_layer = args.cross_template_layer or CROSS_TEMPLATE_CONFIGS.get(ct_prefix) or 24
    ct_results = test_cross_template(ct_layer, device, model_prefix=ct_prefix)
    all_results["cross_template"] = ct_results

    # Save all results to CSV
    save_robustness_csv(all_results, args.output_dir)

    # Print probe vs generation comparison with consistent recall metric
    console.print(f"\n{'='*60}")
    console.print("[bold]Probe vs Generation: Fair Comparison (recall on no_tool class)[/bold]")
    console.print("  Generation 'refusal rate' = recall for no_tool class")
    console.print("  Probe recall_no_tool = recall for no_tool class from k-fold CV\n")

    for model_key in model_layers:
        if model_key not in all_results or "kfold" not in all_results[model_key]:
            continue
        kfold = all_results[model_key]["kfold"]
        probe_recalls = [m["recall_no_tool"] for m in kfold]
        if model_key in GEN_RECALL:
            gen_r = GEN_RECALL[model_key]
            delta = np.mean(probe_recalls) - gen_r
            n_no_tool = kfold[0]["n_no_tool"]
            console.print(f"  {model_key} (n_no_tool per fold ≈ {n_no_tool}):")
            console.print(f"    Generation recall (no_tool): {gen_r:.3f}")
            console.print(
                f"    Probe recall (no_tool):      {np.mean(probe_recalls):.3f} "
                f"± {np.std(probe_recalls):.3f}"
            )
            console.print(f"    Δ:                           [green]+{delta:.3f}[/green]")
        else:
            n_no_tool = kfold[0]["n_no_tool"]
            console.print(f"  {model_key} (n_no_tool per fold ≈ {n_no_tool}):")
            console.print(
                f"    Probe recall (no_tool):      {np.mean(probe_recalls):.3f} "
                f"± {np.std(probe_recalls):.3f}"
            )
            console.print("    (no generation baseline available)")

    # Stratified k-fold vs GroupKFold — quantifies tool-schema leakage in standard CV
    console.print(f"\n{'='*60}")
    console.print("[bold]Stratified k-fold vs GroupKFold (schema leakage diagnostic)[/bold]")
    console.print(
        "  GroupKFold guarantees no tool schema appears in both train and test of the same fold.\n"
    )
    for model_key in model_layers:
        if model_key not in all_results:
            continue
        kfold = all_results[model_key].get("kfold")
        gkfold = all_results[model_key].get("group_kfold")
        if not kfold or not gkfold:
            continue
        kf_f1 = np.mean([m["f1_macro"] for m in kfold])
        gkf_f1 = np.mean([m["f1_macro"] for m in gkfold])
        kf_rec = np.mean([m["recall_no_tool"] for m in kfold])
        gkf_rec = np.mean([m["recall_no_tool"] for m in gkfold])
        console.print(f"  {model_key}:")
        console.print(
            f"    Stratified 5-fold F1 macro: {kf_f1:.4f}   |  GroupKFold F1 macro: "
            f"{gkf_f1:.4f}   (Δ = {gkf_f1 - kf_f1:+.4f})"
        )
        console.print(
            f"    Stratified recall_no_tool:  {kf_rec:.4f}   |  GroupKFold recall_no_tool:  "
            f"{gkf_rec:.4f}   (Δ = {gkf_rec - kf_rec:+.4f})"
        )

    console.print(f"\n{'='*60}")
    console.print("[bold green]ROBUSTNESS EVAL COMPLETE[/bold green]")


if __name__ == "__main__":
    main()
