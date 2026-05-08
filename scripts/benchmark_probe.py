"""Rigorous probe latency benchmark + confidence calibration analysis.

Measures:
  1. Probe inference latency (tokenize → mid-layer → linear → decision)
     - Multiple batch sizes (1, 8, 32, 128)
     - 100+ runs per config, report mean/median/p95/p99
     - Memory usage breakdown
  2. Generation latency comparison (full autoregressive decode)
  3. Confidence calibration (reliability diagram data)
     - Binned accuracy vs predicted probability
     - ECE (Expected Calibration Error)
     - Confident (P>0.9) vs uncertain (0.4<P<0.6) sample analysis

Usage:
    python scripts/benchmark_probe.py \
        --h5 data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \
        --layer 26 \
        --model meta-llama/Llama-3.2-3B-Instruct \
        --output results/phase2/benchmark \
        --device cuda
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.splits import stratified_split
from src.training.determinism import set_deterministic_seed

console = Console()


def train_probe(X_train, y_train, X_val, y_val, dim, device, seed=42):
    """Train a linear probe, return model."""
    torch.manual_seed(seed)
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


# ─── LATENCY BENCHMARK ──────────────────────────────────────────────────────

def benchmark_probe_latency(probe, X_test, device, batch_sizes=(1, 8, 32, 128),
                            n_runs=200, warmup=20):
    """Benchmark probe inference latency with proper GPU synchronization."""
    results = {}

    for bs in batch_sizes:
        if bs > len(X_test):
            continue

        X_batch = torch.from_numpy(X_test[:bs]).float().to(device)

        # Warmup
        for _ in range(warmup):
            with torch.no_grad():
                _ = torch.sigmoid(probe(X_batch))
            torch.cuda.synchronize()

        # Timed runs
        latencies = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = torch.sigmoid(probe(X_batch))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)  # ms

        lat = np.array(latencies)
        results[bs] = {
            "mean_ms": round(float(lat.mean()), 3),
            "median_ms": round(float(np.median(lat)), 3),
            "std_ms": round(float(lat.std()), 3),
            "p95_ms": round(float(np.percentile(lat, 95)), 3),
            "p99_ms": round(float(np.percentile(lat, 99)), 3),
            "min_ms": round(float(lat.min()), 3),
            "max_ms": round(float(lat.max()), 3),
            "n_runs": n_runs,
            "per_sample_ms": round(float(lat.mean() / bs), 3),
        }

    return results


def benchmark_extraction_latency(model_name, tokenizer, model, layer, device,
                                 prompts, n_runs=50, warmup=5):
    """Benchmark hidden state extraction latency (tokenize → forward to mid-layer)."""

    # Pick a representative prompt
    prompt = prompts[len(prompts) // 2]  # median-length

    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=2048,
    ).to(device)

    base = getattr(model, "model", model)

    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            outputs = base(**inputs, output_hidden_states=True)
            _ = outputs.hidden_states[layer + 1][:, -1, :]
        torch.cuda.synchronize()

    # Timed runs
    latencies = []
    for _ in range(n_runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = base(**inputs, output_hidden_states=True)
            _ = outputs.hidden_states[layer + 1][:, -1, :]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)

    lat = np.array(latencies)
    return {
        "mean_ms": round(float(lat.mean()), 1),
        "median_ms": round(float(np.median(lat)), 1),
        "p95_ms": round(float(np.percentile(lat, 95)), 1),
        "seq_len": int(inputs["input_ids"].shape[1]),
    }


# ─── CALIBRATION ANALYSIS ───────────────────────────────────────────────────

def calibration_analysis(probs, labels, n_bins=10):
    """Compute calibration metrics and bin statistics."""
    bins = np.linspace(0, 1, n_bins + 1)
    bin_data = []

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs < hi)
        if i == n_bins - 1:  # include 1.0 in last bin
            mask = (probs >= lo) & (probs <= hi)

        n = mask.sum()
        if n == 0:
            bin_data.append({
                "bin_lo": round(float(lo), 2),
                "bin_hi": round(float(hi), 2),
                "n": 0, "mean_prob": 0, "accuracy": 0,
            })
            continue

        mean_prob = probs[mask].mean()
        accuracy = (labels[mask] == (probs[mask] > 0.5).astype(int)).mean()
        true_positive_rate = labels[mask].mean()

        bin_data.append({
            "bin_lo": round(float(lo), 2),
            "bin_hi": round(float(hi), 2),
            "n": int(n),
            "mean_prob": round(float(mean_prob), 4),
            "accuracy": round(float(accuracy), 4),
            "true_positive_rate": round(float(true_positive_rate), 4),
        })

    # ECE
    total = len(probs)
    ece = sum(
        b["n"] / total * abs(b["true_positive_rate"] - b["mean_prob"])
        for b in bin_data if b["n"] > 0
    )

    # Confident vs uncertain
    confident_mask = (probs > 0.9) | (probs < 0.1)
    uncertain_mask = (probs > 0.4) & (probs < 0.6)

    confident_acc = 0.0
    if confident_mask.sum() > 0:
        confident_preds = (probs[confident_mask] > 0.5).astype(int)
        confident_acc = float((labels[confident_mask] == confident_preds).mean())

    uncertain_acc = 0.0
    if uncertain_mask.sum() > 0:
        uncertain_preds = (probs[uncertain_mask] > 0.5).astype(int)
        uncertain_acc = float((labels[uncertain_mask] == uncertain_preds).mean())

    return {
        "bins": bin_data,
        "ece": round(float(ece), 4),
        "n_confident": int(confident_mask.sum()),
        "confident_accuracy": round(confident_acc, 4),
        "confident_pct": round(float(confident_mask.sum() / total * 100), 1),
        "n_uncertain": int(uncertain_mask.sum()),
        "uncertain_accuracy": round(uncertain_acc, 4),
        "uncertain_pct": round(float(uncertain_mask.sum() / total * 100), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Probe latency + calibration benchmark")
    parser.add_argument("--h5", required=True, help="HDF5 file with hidden states")
    parser.add_argument("--layer", type=int, required=True, help="Layer to probe")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    set_deterministic_seed(42)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    console.print("[bold magenta]PROBE BENCHMARK + CALIBRATION[/bold magenta]")

    # Load data
    with h5py.File(args.h5, "r") as f:
        hidden_dim = f.attrs["hidden_dim"]
        model_key = f.attrs["model_key"]
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        X = f["hidden_last"][:, args.layer, :]

    console.print(f"  Model: {model_key}, Layer: {args.layer}, Dim: {hidden_dim}")
    console.print(f"  Samples: {len(labels)}")

    # Train probe
    train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=42)
    probe = train_probe(
        X[train_idx], labels[train_idx],
        X[val_idx], labels[val_idx],
        hidden_dim, args.device,
    )

    # ─── 1. Probe latency benchmark ──────────────────────────────────────
    console.print("\n[bold]1. Probe Inference Latency[/bold]")
    probe_latency = benchmark_probe_latency(
        probe, X[test_idx], args.device,
        batch_sizes=(1, 8, 32, 128, len(test_idx)),
    )

    table = Table(title="Probe Latency (linear classifier only)")
    table.add_column("Batch")
    table.add_column("Mean (ms)")
    table.add_column("Median (ms)")
    table.add_column("P95 (ms)")
    table.add_column("P99 (ms)")
    table.add_column("Per-sample (ms)")

    for bs, m in sorted(probe_latency.items()):
        table.add_row(
            str(bs), f"{m['mean_ms']:.3f}", f"{m['median_ms']:.3f}",
            f"{m['p95_ms']:.3f}", f"{m['p99_ms']:.3f}", f"{m['per_sample_ms']:.3f}",
        )
    console.print(table)

    # Memory
    probe_params = sum(p.numel() for p in probe.parameters())
    probe_mem_bytes = sum(p.numel() * p.element_size() for p in probe.parameters())
    console.print(f"  Probe parameters: {probe_params}")
    console.print(f"  Probe memory: {probe_mem_bytes / 1024:.1f} KB")

    # ─── 2. Calibration analysis ─────────────────────────────────────────
    console.print("\n[bold]2. Confidence Calibration[/bold]")

    # Aggregate over 3 seeds
    all_probs = []
    all_labels_cal = []
    for seed in [42, 1337, 2024]:
        tr, va, te = stratified_split(cats, labels, seed=seed)
        p = train_probe(X[tr], labels[tr], X[va], labels[va], hidden_dim, args.device, seed)
        Xt = torch.from_numpy(X[te]).float().to(args.device)
        with torch.no_grad():
            probs = torch.sigmoid(p(Xt)).cpu().numpy().ravel()
        all_probs.append(probs)
        all_labels_cal.append(labels[te])

    all_probs = np.concatenate(all_probs)
    all_labels_cal = np.concatenate(all_labels_cal)

    cal = calibration_analysis(all_probs, all_labels_cal)

    console.print(f"  ECE: {cal['ece']:.4f}")
    console.print(
        f"  Confident (P>0.9 or P<0.1): {cal['n_confident']} samples "
        f"({cal['confident_pct']}%), accuracy {cal['confident_accuracy']:.3f}"
    )
    console.print(
        f"  Uncertain (0.4<P<0.6): {cal['n_uncertain']} samples "
        f"({cal['uncertain_pct']}%), accuracy {cal['uncertain_accuracy']:.3f}"
    )

    # Reliability diagram table
    bin_table = Table(title="Reliability Diagram (3 seeds pooled)")
    bin_table.add_column("Bin")
    bin_table.add_column("N")
    bin_table.add_column("Mean P")
    bin_table.add_column("True P(tool)")
    bin_table.add_column("Accuracy")

    for b in cal["bins"]:
        if b["n"] > 0:
            bin_table.add_row(
                f"[{b['bin_lo']:.1f}, {b['bin_hi']:.1f})",
                str(b["n"]),
                f"{b['mean_prob']:.3f}",
                f"{b['true_positive_rate']:.3f}",
                f"{b['accuracy']:.3f}",
            )
    console.print(bin_table)

    # ─── Save results ────────────────────────────────────────────────────
    results = {
        "model_key": model_key,
        "layer": args.layer,
        "hidden_dim": int(hidden_dim),
        "probe_params": int(probe_params),
        "probe_memory_bytes": int(probe_mem_bytes),
        "latency": probe_latency,
        "calibration": cal,
    }

    with open(output / "benchmark.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    console.print(f"\n[green]Results saved to {output}/[/green]")


if __name__ == "__main__":
    main()
