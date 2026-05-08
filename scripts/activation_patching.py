"""Activation steering / patching at the probe layer (Phase 3, Section 2c).

Mode `steering`:
  1. Load BFCL hidden states + train a linear probe at the model's best layer
     using the saved seed=42 split (data/splits/bfcl_v4_splits.npz). The probe
     recipe mirrors scripts/sweep_layers.py exactly.
  2. Extract the probe's weight vector w (shape [hidden_dim]) and unit-normalise
     to w_unit = w / ||w||.
  3. Pick all label_irrelevance == 0 (no-tool) samples in the test split.
  4. Register a forward hook on model.model.layers[probe_layer] that adds
     alpha * w_unit to the LAST token position of the layer's output, but only
     during the prefill pass (the hook closure tracks done_prefill so it
     no-ops on subsequent generation steps).
  5. Generate greedily for alpha in {0, 1, 3, 5, 10, 20} and decode.
  6. Classify each generation via scripts/eval_finetune.classify_response.
  7. Save per-sample CSV + summary JSON with flip rates per alpha.
  8. Polarity sanity check: a small sweep on label_irrelevance == 1 (tool-call)
     samples with negative alpha — pushing into the no-tool half-space should
     suppress tool calls.

Persisted probe weights live at results/phase3/probes/{model_key}_L{layer}.pt
so subsequent runs reuse without retraining.

Sign convention: label_irrelevance == 1 is "tool_needed", so a positive logit
on the linear probe predicts tool_needed. Therefore +alpha * w_unit on a no-tool
sample is the direction that pushes the residual stream toward "tool needed",
which we expect to flip the generation from message to tool call.

Models load in bf16 + device_map="cuda" — no bnb int8 because dequantisation
breaks clean addition into the residual stream.

Usage:
    uv run python scripts/activation_patching.py --mode steering \
        --model-key llama-3.2-3b --n-samples 10 --alphas 0 5 20 --device cuda

    uv run python scripts/activation_patching.py --mode steering \
        --model-key qwen2.5-3b-native --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.progress import track
from rich.table import Table
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse helpers from sibling scripts.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.collect_hidden_states import (  # noqa: E402
    MODEL_CONFIGS,
    format_prompt_native,
    format_prompt_sysprompt,
    load_bfcl_samples,
)
from scripts.eval_finetune import classify_response  # noqa: E402
from src.training.determinism import set_deterministic_seed  # noqa: E402

console = Console()

# Best probe layer per model (matches scripts/cross_model_transfer.py).
BEST_LAYER = {
    "llama-3.2-3b": 26,
    "qwen2.5-3b-native": 24,
}

DEFAULT_ALPHAS = [0.0, 1.0, 3.0, 5.0, 10.0, 20.0]
DEFAULT_NEG_ALPHAS = [0.0, -5.0, -10.0, -20.0]
PROBE_TRAIN_SEED = 42
WILSON_Z = 1.959963984540054  # 95 % two-sided


def wilson_ci(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Wilson score 95 % CI for a binomial proportion. Returns (low, high)."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    margin = (z * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))

# Strict JSON-only tool-call markers. Avoids the lenient natural_call patterns
# in eval_finetune.classify_response that catch verbs like "use/call" + a name —
# those produce false positives when steering pushes a refusal into discursive
# language that mentions a function. The strict classifier is the headline
# metric for activation patching; the lenient one is kept for cross-comparison
# with Phase 2 numbers that used eval_finetune.classify_response.
STRICT_JSON_PATTERNS = [
    r'\{\s*"name"\s*:',
    r'\{\s*"function"\s*:',
    r'\[\s*\{\s*"name"\s*:',
    r"<tool_call>",
    r"<\|tool_call\|>",
    r"<function_call>",
    r"```json\s*\{",
]


def classify_strict(response: str) -> tuple[int, str]:
    """JSON-only tool-call detector. 1 = literal tool-call markup, 0 = no tool.

    Drops the natural-language patterns from eval_finetune.classify_response.
    Returns (label, reason) where reason ∈ {"empty", "json_call",
    "json_parsed_call", "no_json"}.
    """
    text = response.strip()
    if not text:
        return 0, "empty"
    for pattern in STRICT_JSON_PATTERNS:
        if re.search(pattern, text):
            return 1, "json_call"
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "name" in parsed:
            return 1, "json_parsed_call"
        if (
            isinstance(parsed, list)
            and parsed
            and isinstance(parsed[0], dict)
            and "name" in parsed[0]
        ):
            return 1, "json_parsed_call"
    except (json.JSONDecodeError, TypeError, IndexError):
        pass
    return 0, "no_json"


def train_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dim: int,
    device: str,
    seed: int = PROBE_TRAIN_SEED,
) -> tuple[nn.Linear, dict]:
    """Train linear probe with the same recipe as scripts/sweep_layers.py."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = nn.Linear(hidden_dim, 1).to(device)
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

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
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
            best_epoch = ep
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_f1_macro": float(best_f1), "best_epoch": int(best_epoch)}


def evaluate_probe(probe: nn.Linear, X: np.ndarray, y: np.ndarray, device: str) -> dict:
    probe.eval()
    with torch.no_grad():
        logits = probe(torch.from_numpy(X).float().to(device))
        preds = (torch.sigmoid(logits) > 0.5).cpu().numpy().ravel()
    return {
        "f1_macro": float(f1_score(y, preds, average="macro", zero_division=0)),
        "f1_tool": float(f1_score(y, preds, zero_division=0)),
        "f1_no_tool": float(f1_score(y, preds, pos_label=0, zero_division=0)),
    }


def get_or_train_probe(
    model_key: str,
    layer: int,
    h5_path: Path,
    splits_path: Path,
    probe_path: Path,
    device: str,
) -> tuple[torch.Tensor, dict]:
    """Train probe if not cached; return (weight_vector, train_info)."""
    splits = np.load(splits_path, allow_pickle=True)
    train_idx = splits["train_42"]
    val_idx = splits["val_42"]
    test_idx = splits["test_42"]
    sample_ids_split = splits["sample_ids"]

    with h5py.File(h5_path, "r") as f:
        hidden_dim = int(f.attrs["hidden_dim"])
        sample_ids_h5 = f["sample_ids"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        if not np.array_equal(sample_ids_h5, sample_ids_split):
            raise RuntimeError(
                f"sample_ids in {h5_path} differ from {splits_path}; "
                "probe training would index into the wrong rows."
            )
        X = f["hidden_last"][:, layer, :].astype(np.float32)

    info: dict = {
        "model_key": model_key,
        "layer": int(layer),
        "hidden_dim": int(hidden_dim),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
    }

    if probe_path.exists():
        console.print(f"  [cyan]Loading cached probe: {probe_path}[/cyan]")
        state = torch.load(probe_path, map_location=device, weights_only=False)
        probe = nn.Linear(hidden_dim, 1).to(device)
        probe.load_state_dict(state["state_dict"])
        probe.eval()
        info.update(state.get("train_info", {}))
        info["loaded_from_cache"] = True
    else:
        console.print(f"  [cyan]Training probe at layer {layer}...[/cyan]")
        probe, train_info = train_probe(
            X[train_idx], labels[train_idx],
            X[val_idx], labels[val_idx],
            hidden_dim, device, seed=PROBE_TRAIN_SEED,
        )
        info.update(train_info)
        info["loaded_from_cache"] = False
        probe_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": probe.state_dict(), "train_info": train_info,
             "model_key": model_key, "layer": int(layer),
             "hidden_dim": int(hidden_dim)},
            probe_path,
        )
        console.print(f"  [green]Saved probe to {probe_path}[/green]")

    test_metrics = evaluate_probe(probe, X[test_idx], labels[test_idx], device)
    info["test_metrics"] = test_metrics
    console.print(
        f"  Probe val F1_macro={info.get('best_val_f1_macro', float('nan')):.4f}  "
        f"test F1_macro={test_metrics['f1_macro']:.4f}  "
        f"test F1_tool={test_metrics['f1_tool']:.4f}"
    )

    # train_probe returns a bare nn.Linear; weight is shape [1, hidden_dim].
    w = probe.weight.detach().squeeze(0)
    return w.detach().cpu().float(), info


def make_steering_hook(w_unit: torch.Tensor, alpha: float) -> tuple:
    """Build a forward hook that adds alpha * w_unit to the last token position
    of the layer output during the *prefill* pass only.

    Returns (hook_fn, state) where state is a dict {"calls": int, "applied": int}
    that lets the caller verify the hook fired the right number of times.

    Implementation: a closure flag `done_prefill` flips after the first call.
    Subsequent calls (one per generated token) no-op. This relies on the fact
    that HF generation runs prefill on the full prompt as a single forward
    pass, then steps token-by-token. The single-token decode forwards still
    invoke the layer (output shape [B, 1, D]) but the hook ignores them.
    """
    state = {"calls": 0, "applied": 0, "done_prefill": False}

    def hook(module, inputs, output):
        # Decoder layer output is a tuple (hidden_states, ...). Mutate the
        # first element in-place so we don't have to rebuild the tuple.
        state["calls"] += 1
        if state["done_prefill"] or alpha == 0.0:
            state["done_prefill"] = True
            return output
        if isinstance(output, tuple):
            hs = output[0]
        else:
            hs = output
        # hs: [batch, seq, hidden_dim]. Add only at last token of each batch.
        delta = (alpha * w_unit).to(dtype=hs.dtype, device=hs.device)
        hs[:, -1, :] = hs[:, -1, :] + delta
        state["applied"] += 1
        state["done_prefill"] = True
        return output

    return hook, state


def load_model_and_tokenizer(model_key: str, device: str):
    cfg = MODEL_CONFIGS[model_key]
    hf_id = cfg["hf_id"]
    template = cfg["template"]
    console.print(f"[bold]Loading {hf_id} (template={template}) in bf16...[/bold]")
    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, dtype=torch.bfloat16, device_map=device,
    )
    model.eval()
    console.print(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    return model, tok, template


def get_layer_module(model, layer_idx: int):
    """Return model.model.layers[layer_idx] (works for Llama and Qwen2)."""
    base = getattr(model, "model", model)
    return base.layers[layer_idx]


def select_steering_samples(
    samples: list[dict],
    sample_ids_h5: np.ndarray,
    test_idx: np.ndarray,
    label_filter: int,
    n: int,
    rng_seed: int = 0,
) -> list[dict]:
    """Pick first `n` samples in test split with the given label_irrelevance."""
    sample_lookup = {s["id"]: s for s in samples}
    test_ids = sample_ids_h5[test_idx]
    selected: list[dict] = []
    for sid in test_ids:
        s = sample_lookup.get(sid)
        if s is None:
            continue
        if s["label_irrelevance"] == label_filter:
            selected.append(s)
            if len(selected) >= n:
                break
    return selected


@torch.no_grad()
def generate_with_steering(
    model,
    tokenizer,
    prompt: str,
    layer_module,
    w_unit: torch.Tensor,
    alpha: float,
    max_new_tokens: int,
    device: str,
) -> tuple[str, dict]:
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=2048,
    ).to(device)
    hook_fn, hook_state = make_steering_hook(w_unit, alpha)
    handle = layer_module.register_forward_hook(hook_fn)
    try:
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )
    finally:
        handle.remove()
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text, hook_state


def _random_unit_vector(hidden_dim: int, seed: int, device: str) -> torch.Tensor:
    """Reproducible unit-norm vector in R^hidden_dim. Used as a control
    direction for activation patching (gates the causal-direction claim:
    a probe's direction must beat random unit vectors at the same alpha)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(hidden_dim, generator=g, dtype=torch.float32)
    v = v / torch.clamp(v.norm(), min=1e-12)
    return v.to(device)


def run_random_baseline(
    *,
    model,
    tokenizer,
    layer_module,
    no_tool_samples: list[dict],
    alphas: list[float],
    n_random_dirs: int,
    max_new_tokens: int,
    device: str,
    format_fn,
    hidden_dim: int,
    output_dir: Path,
) -> dict:
    """Repeat the positive-alpha sweep with K random unit vectors in place of
    the probe direction. Reports per-alpha tool-call & flip rates per random
    seed, plus mean / max across seeds, so we can compare with the
    probe-direction effect.
    """
    rows: list[dict] = []
    for k in range(n_random_dirs):
        seed = 1000 + k  # arbitrary, deterministic
        v_unit = _random_unit_vector(hidden_dim, seed, device)
        for s in track(no_tool_samples,
                       description=f"Random dir {k+1}/{n_random_dirs}"):
            prompt = format_fn(s, tokenizer)
            for alpha in alphas:
                text, hook_state = generate_with_steering(
                    model, tokenizer, prompt, layer_module, v_unit,
                    float(alpha), max_new_tokens, device,
                )
                pred, parse_reason = classify_response(text)
                pred_strict, parse_reason_strict = classify_strict(text)
                rows.append({
                    "random_seed": seed,
                    "sample_id": s["id"],
                    "category": s["category"],
                    "label_irrelevance": int(s["label_irrelevance"]),
                    "alpha": float(alpha),
                    "is_tool_call_pred": int(pred),
                    "parse_reason": parse_reason,
                    "is_tool_call_pred_strict": int(pred_strict),
                    "parse_reason_strict": parse_reason_strict,
                    "hook_calls": int(hook_state["calls"]),
                    "hook_applied": int(hook_state["applied"]),
                    "generated_text": text[:1000],
                })

    csv_path = output_dir / "random_baseline.csv"
    fieldnames = [
        "random_seed", "sample_id", "category", "label_irrelevance", "alpha",
        "is_tool_call_pred", "parse_reason",
        "is_tool_call_pred_strict", "parse_reason_strict",
        "hook_calls", "hook_applied", "generated_text",
    ]
    with open(csv_path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    console.print(f"[green]Saved {len(rows)} random-baseline rows to {csv_path}[/green]")

    # Aggregate per-(seed, alpha): tool-call & flip rates with Wilson CIs.
    summary: dict = {"per_seed": {}, "per_alpha_summary": {}}
    for k in range(n_random_dirs):
        seed = 1000 + k
        sub = [r for r in rows if r["random_seed"] == seed]
        per_alpha: dict = {}
        for variant, field in (("strict", "is_tool_call_pred_strict"),
                               ("lenient", "is_tool_call_pred")):
            per_alpha[variant] = _aggregate(
                sub, alphas, field, base_value_for_flip=0, flip_when=1,
            )
        summary["per_seed"][str(seed)] = per_alpha

    # Aggregate across seeds for each (variant, alpha): mean / max / min flip rate.
    for variant in ("strict", "lenient"):
        summary["per_alpha_summary"][variant] = {}
        for a in alphas:
            flip_rates = [
                summary["per_seed"][str(1000 + k)][variant][str(a)]["flip_rate"]
                for k in range(n_random_dirs)
            ]
            tool_rates = [
                summary["per_seed"][str(1000 + k)][variant][str(a)]["tool_call_rate"]
                for k in range(n_random_dirs)
            ]
            summary["per_alpha_summary"][variant][str(a)] = {
                "flip_rate_mean": float(np.mean(flip_rates)),
                "flip_rate_min": float(np.min(flip_rates)),
                "flip_rate_max": float(np.max(flip_rates)),
                "flip_rate_per_seed": [float(x) for x in flip_rates],
                "tool_call_rate_mean": float(np.mean(tool_rates)),
                "tool_call_rate_per_seed": [float(x) for x in tool_rates],
                "n_random_dirs": n_random_dirs,
            }
    summary["n_random_dirs"] = n_random_dirs
    summary["random_seeds"] = [1000 + k for k in range(n_random_dirs)]
    return summary


def run_steering(
    model_key: str,
    n_samples: int,
    alphas: list[float],
    neg_alphas: list[float],
    n_polarity_samples: int,
    max_new_tokens: int,
    device: str,
    h5_path: Path,
    splits_path: Path,
    bfcl_data_dir: Path,
    output_dir: Path,
    probe_path: Path,
    random_baseline: bool = False,
    n_random_dirs: int = 5,
):
    layer = BEST_LAYER[model_key]
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1-2. Train (or load) probe; extract direction.
    w_cpu, probe_info = get_or_train_probe(
        model_key, layer, h5_path, splits_path, probe_path, device,
    )
    w_norm = float(w_cpu.norm().item())
    w_unit_cpu = w_cpu / max(w_norm, 1e-12)
    console.print(f"  Probe direction ||w||={w_norm:.4f}")

    # 3. Pick steering targets.
    splits = np.load(splits_path, allow_pickle=True)
    test_idx = splits["test_42"]
    sample_ids_split = splits["sample_ids"]
    samples = load_bfcl_samples(bfcl_data_dir)
    no_tool_samples = select_steering_samples(
        samples, sample_ids_split, test_idx, label_filter=0, n=n_samples,
    )
    tool_samples = select_steering_samples(
        samples, sample_ids_split, test_idx, label_filter=1, n=n_polarity_samples,
    )
    console.print(
        f"  Steering targets: {len(no_tool_samples)} no-tool (positive alpha), "
        f"{len(tool_samples)} tool-needed (negative alpha polarity check)"
    )

    # 4-5. Load model, register hook, sweep alpha, generate.
    model, tokenizer, template = load_model_and_tokenizer(model_key, device)
    format_fn = format_prompt_native if template == "native" else format_prompt_sysprompt
    layer_module = get_layer_module(model, layer)
    w_unit = w_unit_cpu.to(device)

    rows: list[dict] = []

    def _sweep(targets: list[dict], alpha_list: list[float], polarity_tag: str):
        for s in track(targets, description=f"Steering ({polarity_tag})"):
            prompt = format_fn(s, tokenizer)
            for alpha in alpha_list:
                text, hook_state = generate_with_steering(
                    model, tokenizer, prompt, layer_module, w_unit,
                    float(alpha), max_new_tokens, device,
                )
                pred, parse_reason = classify_response(text)
                pred_strict, parse_reason_strict = classify_strict(text)
                rows.append({
                    "sample_id": s["id"],
                    "category": s["category"],
                    "label_irrelevance": int(s["label_irrelevance"]),
                    "polarity_set": polarity_tag,
                    "alpha": float(alpha),
                    "is_tool_call_pred": int(pred),
                    "parse_reason": parse_reason,
                    "is_tool_call_pred_strict": int(pred_strict),
                    "parse_reason_strict": parse_reason_strict,
                    "hook_calls": int(hook_state["calls"]),
                    "hook_applied": int(hook_state["applied"]),
                    "generated_text": text[:1000],
                })

    _sweep(no_tool_samples, alphas, polarity_tag="no_tool_positive_alpha")
    if tool_samples:
        _sweep(tool_samples, neg_alphas, polarity_tag="tool_negative_alpha")

    # 6-7. Save per-sample CSV.
    csv_path = output_dir / "steering.csv"
    fieldnames = [
        "sample_id", "category", "label_irrelevance", "polarity_set", "alpha",
        "is_tool_call_pred", "parse_reason",
        "is_tool_call_pred_strict", "parse_reason_strict",
        "hook_calls", "hook_applied",
        "generated_text",
    ]
    with open(csv_path, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    console.print(f"\n[green]Saved {len(rows)} rows to {csv_path}[/green]")

    # 8. Summary: flip rates per alpha, polarity sanity.
    summary = compute_summary(rows, alphas, neg_alphas)
    summary["model_key"] = model_key
    summary["layer"] = int(layer)
    summary["probe"] = probe_info
    summary["probe_weight_norm"] = float(w_norm)
    summary["alphas_positive"] = [float(a) for a in alphas]
    summary["alphas_negative"] = [float(a) for a in neg_alphas]
    summary["n_no_tool_targets"] = len(no_tool_samples)
    summary["n_tool_targets"] = len(tool_samples)

    if random_baseline:
        console.print(
            f"[bold]Running random-direction control "
            f"(K={n_random_dirs} unit vectors)...[/bold]"
        )
        rb_summary = run_random_baseline(
            model=model, tokenizer=tokenizer, layer_module=layer_module,
            no_tool_samples=no_tool_samples, alphas=alphas,
            n_random_dirs=n_random_dirs, max_new_tokens=max_new_tokens,
            device=device, format_fn=format_fn,
            hidden_dim=int(w_unit.shape[0]), output_dir=output_dir,
        )
        summary["random_baseline"] = rb_summary

    summary_path = output_dir / "steering_summary.json"
    with open(summary_path, "w") as fp:
        json.dump(summary, fp, indent=2, default=float)
    console.print(f"[green]Saved {summary_path}[/green]")

    print_summary_table(summary)
    if random_baseline:
        print_random_baseline_table(summary)


def _aggregate(rows: list[dict], alpha_list: list[float], pred_field: str,
               base_value_for_flip: int, flip_when: int) -> dict:
    """Per-alpha tool-call rates + flip rate vs alpha=0 baseline (one classifier).

    `flip_when` is the predicted label that counts as a flip when the
    baseline (alpha=0) had `base_value_for_flip`. For positive-alpha runs on
    no-tool samples: base=0, flip_when=1 (steered into tool call). For the
    negative-alpha polarity check: base=1, flip_when=0 (suppressed tool call).
    """
    out: dict = {}
    baseline_by_id: dict[str, int] = {}
    for r in rows:
        if r["alpha"] == 0.0:
            baseline_by_id[r["sample_id"]] = r[pred_field]
    for a in alpha_list:
        sub = [r for r in rows if r["alpha"] == float(a)]
        n = len(sub)
        n_tool = sum(1 for r in sub if r[pred_field] == 1)
        flips = 0
        n_with_baseline = 0
        for r in sub:
            base = baseline_by_id.get(r["sample_id"])
            if base is None:
                continue
            n_with_baseline += 1
            if base == base_value_for_flip and r[pred_field] == flip_when:
                flips += 1
        tool_low, tool_high = wilson_ci(n_tool, n)
        flip_low, flip_high = wilson_ci(flips, n_with_baseline)
        out[str(a)] = {
            "n": n,
            "tool_call_count": n_tool,
            "tool_call_rate": (n_tool / n) if n else 0.0,
            "tool_call_rate_ci95": [tool_low, tool_high],
            "flip_count": flips,
            "flip_rate": (flips / n_with_baseline) if n_with_baseline else 0.0,
            "flip_rate_ci95": [flip_low, flip_high],
            "n_with_baseline": n_with_baseline,
        }
    return out


def compute_summary(rows: list[dict], alphas: list[float], neg_alphas: list[float]) -> dict:
    """Per-alpha tool-call rates + flip rate vs alpha=0 baseline.

    Reports two parallel views:
      - `lenient` uses eval_finetune.classify_response (matches Phase 2 numbers)
      - `strict` uses classify_strict (JSON-only; headline metric for paper)
    """
    pos_rows = [r for r in rows if r["polarity_set"] == "no_tool_positive_alpha"]
    neg_rows = [r for r in rows if r["polarity_set"] == "tool_negative_alpha"]

    summary: dict = {
        "lenient": {
            "per_alpha": _aggregate(pos_rows, alphas, "is_tool_call_pred",
                                    base_value_for_flip=0, flip_when=1),
            "polarity_sanity": _aggregate(neg_rows, neg_alphas, "is_tool_call_pred",
                                          base_value_for_flip=1, flip_when=0)
            if neg_rows else {},
        },
        "strict": {
            "per_alpha": _aggregate(pos_rows, alphas, "is_tool_call_pred_strict",
                                    base_value_for_flip=0, flip_when=1),
            "polarity_sanity": _aggregate(neg_rows, neg_alphas, "is_tool_call_pred_strict",
                                          base_value_for_flip=1, flip_when=0)
            if neg_rows else {},
        },
    }
    # Backward-compatible top-level keys (default = lenient).
    summary["per_alpha"] = summary["lenient"]["per_alpha"]
    summary["polarity_sanity"] = summary["lenient"]["polarity_sanity"]
    return summary


def print_summary_table(summary: dict) -> None:
    for variant in ("strict", "lenient"):
        block = summary.get(variant, {})
        pos = block.get("per_alpha", {})
        if pos:
            table = Table(
                title=f"[{variant}] no-tool samples + positive alpha (flip = msg→tool)",
            )
            table.add_column("alpha", justify="right")
            table.add_column("n", justify="right")
            table.add_column("tool-call rate", justify="right")
            table.add_column("flip rate", justify="right")
            for a_str, m in sorted(pos.items(), key=lambda kv: float(kv[0])):
                table.add_row(
                    a_str, str(m["n"]),
                    f"{m['tool_call_rate']:.3f} ({m['tool_call_count']}/{m['n']})",
                    f"{m['flip_rate']:.3f} ({m['flip_count']}/{m['n_with_baseline']})",
                )
            console.print(table)

        neg = block.get("polarity_sanity", {})
        if neg:
            table2 = Table(
                title=f"[{variant}] tool-needed + negative alpha (flip = tool→msg)",
            )
            table2.add_column("alpha", justify="right")
            table2.add_column("n", justify="right")
            table2.add_column("tool-call rate", justify="right")
            table2.add_column("suppression rate", justify="right")
            for a_str, m in sorted(neg.items(), key=lambda kv: float(kv[0])):
                table2.add_row(
                    a_str, str(m["n"]),
                    f"{m['tool_call_rate']:.3f} ({m['tool_call_count']}/{m['n']})",
                    f"{m['flip_rate']:.3f} ({m['flip_count']}/{m['n_with_baseline']})",
                )
            console.print(table2)


def print_random_baseline_table(summary: dict) -> None:
    rb = summary.get("random_baseline")
    if not rb:
        return
    pos = summary.get("strict", {}).get("per_alpha", {})
    rb_strict = rb.get("per_alpha_summary", {}).get("strict", {})
    table = Table(
        title=f"random-direction control vs probe direction "
              f"(K={rb.get('n_random_dirs')} random unit vectors, strict classifier)",
    )
    table.add_column("alpha", justify="right")
    table.add_column("probe flip rate", justify="right")
    table.add_column("random flip rate (mean / max)", justify="right")
    for a_str in sorted(rb_strict.keys(), key=float):
        probe_flip = pos.get(a_str, {}).get("flip_rate", float("nan"))
        rb_row = rb_strict[a_str]
        table.add_row(
            a_str,
            f"{probe_flip:.3f}",
            f"{rb_row['flip_rate_mean']:.3f}  /  {rb_row['flip_rate_max']:.3f}",
        )
    console.print(table)


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3 / Section 2c: activation steering at probe layer",
    )
    parser.add_argument("--mode", choices=["steering"], default="steering")
    parser.add_argument(
        "--model-key", required=True, choices=list(BEST_LAYER.keys()),
        help="Model whose probe direction we steer with",
    )
    parser.add_argument("--n-samples", type=int, default=20,
                        help="Number of no-tool test samples to steer")
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS,
                        help="Positive-alpha sweep (alpha=0 must be present for "
                             "the flip-rate baseline)")
    parser.add_argument("--neg-alphas", type=float, nargs="+", default=DEFAULT_NEG_ALPHAS,
                        help="Negative-alpha sweep for polarity sanity check")
    parser.add_argument("--n-polarity-samples", type=int, default=100,
                        help="Number of tool-needed samples for polarity check "
                             "(needs to be large enough that Wilson CIs support "
                             "the asymmetry claim)")
    parser.add_argument("--random-baseline", action="store_true",
                        help="Also run K random unit-vector control directions at "
                             "the same alpha grid (gates the causal-direction "
                             "claim against random-direction confounds)")
    parser.add_argument("--n-random-dirs", type=int, default=5,
                        help="K random unit-vector directions for --random-baseline")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--h5", default=None,
                        help="Hidden states H5 (default: data/hidden_states/<model>/bfcl_v4.h5)")
    parser.add_argument("--splits", default="data/splits/bfcl_v4_splits.npz")
    parser.add_argument(
        "--bfcl-data",
        default="data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
    )
    parser.add_argument("--output", default=None,
                        help="Output dir (default: results/phase3/activation_patching/<model>)")
    parser.add_argument(
        "--probe-path", default=None,
        help="Probe weight cache (default: results/phase3/probes/<model>_L<layer>.pt)",
    )
    args = parser.parse_args()
    set_deterministic_seed(PROBE_TRAIN_SEED)

    h5_path = Path(args.h5) if args.h5 else Path(
        f"data/hidden_states/{args.model_key}/bfcl_v4.h5"
    )
    output_dir = Path(args.output) if args.output else Path(
        f"results/phase3/activation_patching/{args.model_key}"
    )
    layer = BEST_LAYER[args.model_key]
    probe_path = Path(args.probe_path) if args.probe_path else Path(
        f"results/phase3/probes/{args.model_key}_L{layer}.pt"
    )

    if 0.0 not in args.alphas:
        raise SystemExit(
            "alpha=0 must be in --alphas (used as the unperturbed baseline "
            "for the flip-rate metric)."
        )

    console.print(f"[bold]Mode: {args.mode}  model: {args.model_key}  layer: {layer}[/bold]")

    if args.mode == "steering":
        run_steering(
            model_key=args.model_key,
            n_samples=args.n_samples,
            alphas=list(args.alphas),
            neg_alphas=list(args.neg_alphas),
            n_polarity_samples=args.n_polarity_samples,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            h5_path=h5_path,
            splits_path=Path(args.splits),
            bfcl_data_dir=Path(args.bfcl_data),
            output_dir=output_dir,
            probe_path=probe_path,
            random_baseline=args.random_baseline,
            n_random_dirs=args.n_random_dirs,
        )
    else:  # pragma: no cover - currently only steering supported
        raise SystemExit(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
