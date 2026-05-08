"""[Exploratory] Multi-turn probe evaluation on BFCL v4 multi-turn data.

This is an exploratory evaluation kept for reference; results land in
`results/exploratory/multiturn/` and are NOT included in the headline
numbers (see `results/exploratory/README.md`).

Caveat for `--mode last_turn`: prior assistant tool-call turns are
teacher-forced with placeholder arguments and synthetic results (see
the docstring of `scripts/collect_hidden_states_multiturn.py`). The
probe therefore sees a synthetic conversational shape, not a realistic
multi-turn distribution.

For each (model, mode):
  A. Apply Phase 1 single-turn probe (trained on bfcl_v4.h5 train split)
     zero-shot to the 600 multi-turn samples.
  B. Train a multi-turn probe (5-fold CV on the 600 multi-turn samples,
     stratified by category × label).

Modes:
  --mode turn1     -- single user turn from multi-turn samples (no history)
  --mode last_turn -- full conversation with synthetic prior tool calls

The single-turn probe is cached at results/phase3/probes/<model_key>_L<layer>.pt
(trained by activation_patching.py or this script if missing).

Output:
  results/exploratory/multiturn/<model_key>/<mode>_eval.csv
  results/exploratory/multiturn/<model_key>/<mode>_summary.json

Usage:
    uv run python scripts/multiturn_eval.py --model-key llama-3.2-3b --mode turn1
    uv run python scripts/multiturn_eval.py --model-key llama-3.2-3b --mode last_turn
    uv run python scripts/multiturn_eval.py --model-key qwen2.5-3b-native --mode turn1
    uv run python scripts/multiturn_eval.py --model-key qwen2.5-3b-native --mode last_turn
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.activation_patching import get_or_train_probe, train_probe  # noqa: E402
from scripts.collect_hidden_states_multiturn import (  # noqa: E402
    load_multiturn_samples,
)
from src.training.determinism import set_deterministic_seed  # noqa: E402

console = Console()

BEST_LAYER = {"llama-3.2-3b": 26, "qwen2.5-3b-native": 24}
SEEDS = [42, 1337, 2024]


def load_h5(path: Path, layer: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        X = f["hidden_last"][:, layer, :].astype(np.float32)
        y = f["label_irrelevance"][:].astype(int)
        cats = f["categories"][:].astype(str)
        sids = f["sample_ids"][:].astype(str)
    return X, y, cats, sids


def metrics(y_true: np.ndarray, logits: np.ndarray) -> dict:
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs > 0.5).astype(int)
    out = {
        "n": int(len(y_true)),
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "f1_tool": float(f1_score(y_true, preds, zero_division=0)),
        "f1_no_tool": float(f1_score(y_true, preds, pos_label=0, zero_division=0)),
        "recall_no_tool": float(recall_score(y_true, preds, pos_label=0, zero_division=0)),
        "recall_tool": float(recall_score(y_true, preds, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        out["auc"] = float(roc_auc_score(y_true, probs))
    else:
        out["auc"] = float("nan")
    return out


def predict_logits(probe: nn.Linear, X: np.ndarray, device: str) -> np.ndarray:
    probe.eval()
    with torch.no_grad():
        return probe(torch.from_numpy(X).float().to(device)).cpu().numpy().ravel()


def per_category_breakdown(
    y: np.ndarray, logits: np.ndarray, cats: np.ndarray,
) -> dict[str, dict]:
    out = {}
    for c in np.unique(cats):
        m = cats == c
        out[c] = metrics(y[m], logits[m])
    return out


def run_zero_shot_transfer(
    model_key: str,
    layer: int,
    mt_X: np.ndarray,
    mt_y: np.ndarray,
    mt_cats: np.ndarray,
    bfcl_h5: Path,
    splits_path: Path,
    probe_path: Path,
    device: str,
) -> dict:
    """Apply single-turn probe (cached or trained on bfcl_v4 train split) to multi-turn."""
    _w, train_info = get_or_train_probe(
        model_key, layer, bfcl_h5, splits_path, probe_path, device,
    )
    state = torch.load(probe_path, map_location=device, weights_only=False)
    probe = nn.Linear(state["hidden_dim"], 1).to(device)
    probe.load_state_dict(state["state_dict"])
    probe.eval()

    logits = predict_logits(probe, mt_X, device)
    overall = metrics(mt_y, logits)
    by_cat = per_category_breakdown(mt_y, logits, mt_cats)

    # Reference: same probe on the saved BFCL test split (sanity).
    splits = np.load(splits_path, allow_pickle=True)
    test_idx = splits["test_42"]
    with h5py.File(bfcl_h5, "r") as f:
        X_ref = f["hidden_last"][:, layer, :].astype(np.float32)[test_idx]
        y_ref = f["label_irrelevance"][:].astype(int)[test_idx]
    ref = metrics(y_ref, predict_logits(probe, X_ref, device))

    return {
        "probe_train_info": train_info,
        "bfcl_test_reference": ref,
        "multiturn_overall": overall,
        "multiturn_per_category": by_cat,
    }


def run_in_distribution_cv(
    X: np.ndarray, y: np.ndarray, cats: np.ndarray,
    hidden_dim: int, device: str,
    *,
    groups: np.ndarray | None = None,
) -> dict:
    """5-fold CV on multi-turn data.

    `groups=None`  → StratifiedKFold by (category, label). Function-schema
                     leakage possible (same `involved_classes` combo can
                     appear in train and test of the same fold).
    `groups=...`   → GroupKFold by `groups`, no schema leakage. Per-fold
                     stratification is sacrificed (sklearn StratifiedGroupKFold
                     would help but its inner-split semantics are awkward
                     for our 80/20 early-stopping carve-out).
    """
    strata = np.array([f"{c}_{lab}" for c, lab in zip(cats, y)])
    use_groups = groups is not None
    fold_metrics = []
    fold_logits_all = np.zeros(len(y), dtype=float)
    fold_assignments = np.full(len(y), -1, dtype=int)
    for seed in SEEDS:
        if use_groups:
            # GroupKFold itself is deterministic and ignores random_state. We
            # shuffle group order with `seed` so different seeds explore
            # different fold partitions.
            unique_groups = np.array(sorted(set(groups.tolist())))
            rng_outer = np.random.RandomState(seed)
            shuffled = unique_groups.copy()
            rng_outer.shuffle(shuffled)
            shuffle_map = {g: i for i, g in enumerate(shuffled)}
            shuffled_groups = np.array([shuffle_map[g] for g in groups])
            splitter_iter = GroupKFold(n_splits=5).split(X, y, shuffled_groups)
        else:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            splitter_iter = skf.split(X, strata)
        for fold_id, (train_idx, test_idx) in enumerate(splitter_iter):
            # 80/20 inner split on train_idx for early stopping.
            rng = np.random.RandomState(seed * 100 + fold_id)
            inner = rng.permutation(len(train_idx))
            cut = int(0.8 * len(inner))
            tr = train_idx[inner[:cut]]
            va = train_idx[inner[cut:]]

            probe, info = train_probe(
                X[tr], y[tr], X[va], y[va], hidden_dim, device, seed=seed,
            )
            logits = predict_logits(probe, X[test_idx], device)
            m = metrics(y[test_idx], logits)
            m["seed"] = seed
            m["fold"] = fold_id
            m["best_val_f1_macro"] = info["best_val_f1_macro"]
            fold_metrics.append(m)
            if seed == SEEDS[0]:
                fold_logits_all[test_idx] = logits
                fold_assignments[test_idx] = fold_id

    keys = ["f1_macro", "f1_tool", "f1_no_tool", "recall_no_tool", "auc"]
    summary = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics if not np.isnan(m[k])]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return {"per_fold": fold_metrics, "summary_3seed_5fold": summary,
            "first_seed_oof_logits": fold_logits_all.tolist(),
            "first_seed_fold_assignments": fold_assignments.tolist()}


def print_table(label: str, m: dict) -> None:
    t = Table(title=label)
    t.add_column("metric", justify="right")
    t.add_column("value", justify="right")
    for k in ["n", "n_pos", "n_neg", "f1_macro", "f1_tool", "f1_no_tool",
              "recall_no_tool", "recall_tool", "auc"]:
        if k in m:
            v = m[k]
            t.add_row(k, f"{v:.4f}" if isinstance(v, float) else str(v))
    console.print(t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True, choices=list(BEST_LAYER.keys()))
    parser.add_argument("--mode", choices=["turn1", "last_turn"], required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--bfcl-h5", default=None,
        help="Single-turn H5 (default: data/hidden_states/<model>/bfcl_v4.h5)",
    )
    parser.add_argument(
        "--multiturn-h5", default=None,
        help="Multi-turn H5 (default: data/hidden_states/<model>/bfcl_v4_multiturn_<mode>.h5)",
    )
    parser.add_argument("--splits", default="data/splits/bfcl_v4_splits.npz")
    parser.add_argument(
        "--probe-path", default=None,
        help="Single-turn probe cache (default: results/phase3/probes/<model>_L<layer>.pt)",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--group-split", action="store_true",
        help="Use GroupKFold by `involved_classes` to prevent function-schema "
             "leakage between train and test folds",
    )
    parser.add_argument(
        "--bfcl-data",
        default="data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
        help="Used only with --group-split to pull involved_classes per sample",
    )
    args = parser.parse_args()

    set_deterministic_seed(42)
    layer = BEST_LAYER[args.model_key]
    bfcl_h5 = Path(args.bfcl_h5) if args.bfcl_h5 else Path(
        f"data/hidden_states/{args.model_key}/bfcl_v4.h5"
    )
    mt_h5 = Path(args.multiturn_h5) if args.multiturn_h5 else Path(
        f"data/hidden_states/{args.model_key}/bfcl_v4_multiturn_{args.mode}.h5"
    )
    probe_path = Path(args.probe_path) if args.probe_path else Path(
        f"results/phase3/probes/{args.model_key}_L{layer}.pt"
    )
    output_dir = Path(args.output_dir) if args.output_dir else Path(
        f"results/phase3/multiturn/{args.model_key}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold]model: {args.model_key}  layer: {layer}  mode: {args.mode}[/bold]")
    console.print(f"  bfcl single-turn: {bfcl_h5}")
    console.print(f"  multiturn:        {mt_h5}")

    mt_X, mt_y, mt_cats, mt_sids = load_h5(mt_h5, layer)
    console.print(f"  Multi-turn samples: {len(mt_y)}  pos={int(mt_y.sum())}  "
                  f"neg={int((mt_y == 0).sum())}")

    # A. Zero-shot transfer (single-turn probe -> multi-turn).
    console.rule("[bold]A. Zero-shot transfer (single-turn probe -> multi-turn)[/bold]")
    transfer = run_zero_shot_transfer(
        args.model_key, layer, mt_X, mt_y, mt_cats, bfcl_h5,
        Path(args.splits), probe_path, args.device,
    )
    print_table(
        f"BFCL test reference (single-turn probe on single-turn test, layer {layer})",
        transfer["bfcl_test_reference"],
    )
    print_table(
        f"Multi-turn ALL (n={len(mt_y)}) — zero-shot single-turn probe",
        transfer["multiturn_overall"],
    )
    for cat, m in transfer["multiturn_per_category"].items():
        print_table(f"Multi-turn {cat}", m)

    # B. In-distribution multi-turn probe (5-fold CV, 3 seeds).
    console.rule("[bold]B. In-distribution multi-turn probe (5-fold CV, 3 seeds)[/bold]")
    with h5py.File(mt_h5, "r") as f:
        hidden_dim = int(f.attrs["hidden_dim"])
    groups_arr: np.ndarray | None = None
    if args.group_split:
        bfcl_samples = load_multiturn_samples(Path(args.bfcl_data))
        sid_to_group = {
            s["id"]: ",".join(sorted(s["involved_classes"])) for s in bfcl_samples
        }
        groups_arr = np.array([sid_to_group[sid] for sid in mt_sids])
        n_groups = len(set(groups_arr.tolist()))
        console.print(
            f"  [cyan]GroupKFold by involved_classes — {n_groups} distinct groups "
            f"across {len(groups_arr)} samples[/cyan]"
        )
    in_dist = run_in_distribution_cv(
        mt_X, mt_y, mt_cats, hidden_dim, args.device, groups=groups_arr,
    )
    summary = in_dist["summary_3seed_5fold"]
    t = Table(title="In-distribution 5-fold CV (3 seeds, mean ± std)")
    t.add_column("metric")
    t.add_column("mean ± std")
    for k, v in summary.items():
        t.add_row(k, f"{v['mean']:.4f} ± {v['std']:.4f}")
    console.print(t)

    # Save artifacts.
    csv_path = output_dir / f"{args.mode}_per_sample.csv"
    fieldnames = ["sample_id", "category", "label", "transfer_logit", "transfer_pred"]
    with open(csv_path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        # Re-load probe for per-sample logit dump.
        state = torch.load(probe_path, map_location=args.device, weights_only=False)
        probe = nn.Linear(state["hidden_dim"], 1).to(args.device)
        probe.load_state_dict(state["state_dict"])
        probe.eval()
        logits = predict_logits(probe, mt_X, args.device)
        preds = (logits > 0.0).astype(int)
        for sid, cat, lab, lo, pr in zip(mt_sids, mt_cats, mt_y, logits, preds):
            writer.writerow({
                "sample_id": sid, "category": cat, "label": int(lab),
                "transfer_logit": float(lo), "transfer_pred": int(pr),
            })

    summary_path = output_dir / (
        f"{args.mode}_summary{'_groupsplit' if args.group_split else ''}.json"
    )
    with open(summary_path, "w") as fp:
        json.dump({
            "model_key": args.model_key,
            "layer": layer,
            "mode": args.mode,
            "n_multiturn": int(len(mt_y)),
            "cv_split": "group_kfold_by_involved_classes" if args.group_split
            else "stratified_kfold_by_category_x_label",
            "transfer": {
                "probe_train_info": transfer["probe_train_info"],
                "bfcl_test_reference": transfer["bfcl_test_reference"],
                "multiturn_overall": transfer["multiturn_overall"],
                "multiturn_per_category": transfer["multiturn_per_category"],
            },
            "in_distribution": {
                "summary_3seed_5fold": in_dist["summary_3seed_5fold"],
                "n_folds": len(in_dist["per_fold"]),
            },
        }, fp, indent=2, default=float)
    console.print(f"\n[green]Saved {csv_path}[/green]")
    console.print(f"[green]Saved {summary_path}[/green]")


if __name__ == "__main__":
    main()
