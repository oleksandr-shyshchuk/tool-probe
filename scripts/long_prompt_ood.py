"""Length-robustness ablation — does the probe survive a longer-than-training prompt?

Tests the deployability of the gating signal under prompt-length
expansion. **This is not OOD**: the filler turns are drawn from the
BFCL train pool, on which the probe was trained — so the probe has
seen the filler content. The script name is historical; the experiment
isolates length sensitivity, not content distribution shift.

Construction:
  For each test sample (n=522, seed=42 BFCL test split), prepend K
  user/assistant turn pairs drawn at random from the BFCL train pool.
  Prepended assistant responses are short canned acknowledgments
  ("Sure, let me know how I can help.") to keep the chat template valid
  (alternating roles). The TARGET user turn is the ORIGINAL test
  sample's question; its tools and category are unchanged.

  This isolates one variable: the target user request now appears later
  in a longer prompt, but the request itself and the toolset are
  identical to the in-distribution evaluation. Any drop in F1 /
  recall_no_tool is attributable to length / position-in-prompt
  effects, not to content shift.

Usage:
    PYTHONHASHSEED=0 uv run python scripts/long_prompt_ood.py \
        --model-key llama-3.2-3b --filler-k 2

    PYTHONHASHSEED=0 uv run python scripts/long_prompt_ood.py \
        --model-key qwen2.5-3b-native --filler-k 2

Outputs:
    results/phase2/long_prompt_ood/<model_key>/
        predictions.csv     # one row per test sample
        metrics.json        # F1_macro, recall_no_tool, AUC, prompt-length stats
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from rich.progress import track
from rich.table import Table
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse model configs and prompt formatters from the canonical extraction
# pipeline so the long-prompt run is identical to in-distribution extraction
# except for the prepended filler turns.
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.collect_hidden_states import (  # noqa: E402
    MODEL_CONFIGS,
    format_prompt_native,
    format_prompt_sysprompt,
    load_bfcl_samples,
)
from src.training.determinism import set_deterministic_seed  # noqa: E402

console = Console()

# Probe layer per model (single-turn-best from Phase 1 layer sweep).
BEST_LAYER = {
    "llama-3.2-3b": 26,
    "qwen2.5-3b-native": 24,
}

# Canned assistant acknowledgment placed between user turns to keep the chat
# template's role alternation valid. Kept short so prompt-length growth is
# dominated by the user filler content, not by canned responses.
ASSISTANT_ACK = "Got it — let me know if there's anything else I can help with."


def load_probe_weights(probe_path: Path) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Load saved Phase 1 / Phase 3 probe weights from .pt cache."""
    payload = torch.load(probe_path, weights_only=False, map_location="cpu")
    state = payload["state_dict"]
    w = state["weight"].squeeze(0).float()      # [hidden_dim]
    b = state["bias"].squeeze().float()         # scalar
    layer = int(payload["layer"])
    return w, b, layer


def build_augmented_messages(
    target_msgs: list[dict], filler_samples: list[dict], k: int,
) -> list[dict]:
    """Prepend k (user, assistant_ack) pairs from filler_samples before target.

    The target's *first* user turn is preserved verbatim; only the conversation
    history before it changes. We pull the first user message from each filler
    sample, drop everything else (some BFCL samples have multi-turn structure
    that is irrelevant for noise generation here).
    """
    pairs: list[dict] = []
    for f in filler_samples[:k]:
        # First user message from the filler — every BFCL sample has one.
        first_user = next(
            (m for m in f["question_msgs"] if m.get("role") == "user"), None,
        )
        if first_user is None:
            continue
        pairs.append({"role": "user", "content": first_user["content"]})
        pairs.append({"role": "assistant", "content": ASSISTANT_ACK})
    return pairs + list(target_msgs)


def collect_long_prompts(
    model_key: str,
    filler_k: int,
    output_dir: Path,
    bfcl_data_dir: Path,
    splits_path: Path,
    probes_dir: Path,
    max_length: int,
    device: str,
    seed: int,
):
    set_deterministic_seed(seed)
    rng = np.random.default_rng(seed)

    config = MODEL_CONFIGS[model_key]
    hf_id = config["hf_id"]
    template = config["template"]
    layer = BEST_LAYER[model_key]

    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load probe weights (single-turn probe at the model's best layer)
    probe_path = probes_dir / f"{model_key}_L{layer}.pt"
    if not probe_path.exists():
        raise FileNotFoundError(
            f"Probe weights not found at {probe_path}. Run "
            f"scripts/activation_patching.py --model-key {model_key} once "
            f"so the probe is cached, then retry."
        )
    w_probe, b_probe, layer_chk = load_probe_weights(probe_path)
    assert layer_chk == layer, f"Probe layer mismatch: {layer_chk} != {layer}"
    console.print(
        f"  Probe loaded from {probe_path} (layer {layer}, "
        f"||w||={float(w_probe.norm()):.4f})"
    )

    # ── 2. Load BFCL samples and the saved deterministic test split.
    samples = load_bfcl_samples(bfcl_data_dir)
    samples_by_id = {s["id"]: s for s in samples}
    splits = np.load(splits_path, allow_pickle=True)
    test_idx = splits["test_42"]
    train_idx = splits["train_42"]
    sample_ids_split = splits["sample_ids"]

    test_ids = [str(sample_ids_split[i]) for i in test_idx]
    train_ids = [str(sample_ids_split[i]) for i in train_idx]
    test_samples = [samples_by_id[sid] for sid in test_ids if sid in samples_by_id]
    train_samples = [samples_by_id[sid] for sid in train_ids if sid in samples_by_id]
    console.print(
        f"  Test n={len(test_samples)}, "
        f"filler pool n={len(train_samples)} (train_42)"
    )

    # ── 3. Pre-pick filler samples per test row, deterministically.
    # Each test row gets `k` filler samples drawn without replacement from the
    # train pool. Same RNG draw for every (model, k) when seed is fixed.
    fillers_per_row: list[list[dict]] = []
    for _ in test_samples:
        idxs = rng.choice(len(train_samples), size=max(filler_k, 1), replace=False)
        fillers_per_row.append([train_samples[int(i)] for i in idxs])

    # ── 4. Load model + tokenizer (matches collect_hidden_states.py recipe).
    console.print(f"[bold]Loading {hf_id} (template={template}) in bf16...[/bold]")
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        hf_id, device_map=device, dtype=torch.bfloat16,
    )
    model.eval()
    console.print(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    format_fn = format_prompt_native if template == "native" else format_prompt_sysprompt

    # ── 5. Forward pass per sample, capture hidden state at last token.
    # We only need ONE layer, so request output_hidden_states=True and pull
    # layer L immediately on GPU.
    n = len(test_samples)
    hidden_dim = model.config.hidden_size
    H = np.zeros((n, hidden_dim), dtype=np.float32)
    prompt_lens_baseline = np.zeros(n, dtype=np.int32)
    prompt_lens_augmented = np.zeros(n, dtype=np.int32)
    sample_ids_out: list[str] = []
    labels: list[int] = []
    categories: list[str] = []

    try:
        input_device = next(model.get_input_embeddings().parameters()).device
    except Exception:
        input_device = torch.device(device)

    for i, (target, fillers) in enumerate(track(
        list(zip(test_samples, fillers_per_row)),
        description=f"Forward pass (k={filler_k})...",
    )):
        # Baseline prompt for length-comparison only (no extraction).
        baseline_prompt = format_fn(target, tokenizer)
        baseline_ids = tokenizer(
            baseline_prompt, return_tensors="pt",
            add_special_tokens=False,  # chat template already added BOS
        )["input_ids"]
        prompt_lens_baseline[i] = int(baseline_ids.shape[1])

        # Augmented prompt: same `target` but with K filler (user, assistant) pairs prepended.
        target_aug = dict(target)
        target_aug["question_msgs"] = build_augmented_messages(
            target["question_msgs"], fillers, filler_k,
        )
        aug_prompt = format_fn(target_aug, tokenizer)

        inputs = tokenizer(
            aug_prompt, return_tensors="pt", truncation=True,
            max_length=max_length, add_special_tokens=False,
        ).to(input_device)
        seq_len = int(inputs["input_ids"].shape[1])
        prompt_lens_augmented[i] = seq_len

        with torch.no_grad():
            base = getattr(model, "model", model)
            outputs = base(**inputs, output_hidden_states=True)
        # outputs.hidden_states[0] is the embedding; index `layer+1` -> after layer `layer`.
        h = outputs.hidden_states[layer + 1].squeeze(0)[seq_len - 1]  # [hidden_dim]
        H[i] = h.float().cpu().numpy()

        sample_ids_out.append(target["id"])
        labels.append(int(target["label_irrelevance"]))
        categories.append(target["category"])

        del outputs, h
        if i % 50 == 0:
            torch.cuda.empty_cache()

    # ── 6. Apply probe.
    H_t = torch.from_numpy(H)
    logits = (H_t @ w_probe + b_probe).numpy()  # [n]
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs > 0.5).astype(int)
    labels_arr = np.array(labels, dtype=int)

    # ── 7. Metrics.
    f1_macro = float(f1_score(labels_arr, preds, average="macro", zero_division=0))
    f1_tool = float(f1_score(labels_arr, preds, pos_label=1, zero_division=0))
    f1_no_tool = float(f1_score(labels_arr, preds, pos_label=0, zero_division=0))
    recall_no_tool = float(
        recall_score(labels_arr, preds, pos_label=0, zero_division=0),
    )
    precision_no_tool = float(
        precision_score(labels_arr, preds, pos_label=0, zero_division=0),
    )
    auc = float(roc_auc_score(labels_arr, probs)) if len(set(labels_arr)) > 1 else float("nan")

    metrics = {
        "model_key": model_key,
        "layer": layer,
        "filler_k": filler_k,
        "n_samples": int(n),
        "n_no_tool": int((labels_arr == 0).sum()),
        "n_tool": int((labels_arr == 1).sum()),
        "f1_macro": f1_macro,
        "f1_tool": f1_tool,
        "f1_no_tool": f1_no_tool,
        "recall_no_tool": recall_no_tool,
        "precision_no_tool": precision_no_tool,
        "roc_auc": auc,
        "prompt_len_baseline": {
            "mean": float(prompt_lens_baseline.mean()),
            "median": float(np.median(prompt_lens_baseline)),
            "p95": float(np.percentile(prompt_lens_baseline, 95)),
            "max": int(prompt_lens_baseline.max()),
        },
        "prompt_len_augmented": {
            "mean": float(prompt_lens_augmented.mean()),
            "median": float(np.median(prompt_lens_augmented)),
            "p95": float(np.percentile(prompt_lens_augmented, 95)),
            "max": int(prompt_lens_augmented.max()),
        },
        "length_growth_factor_median": float(
            np.median(prompt_lens_augmented) / max(np.median(prompt_lens_baseline), 1)
        ),
        "n_truncated": int((prompt_lens_augmented >= max_length).sum()),
        "max_length": int(max_length),
        "seed": seed,
        "splits_path": str(splits_path),
        "probe_path": str(probe_path),
    }

    # ── 8. Save.
    csv_path = output_dir / "predictions.csv"
    with open(csv_path, "w") as fp:
        fp.write(
            "sample_id,category,label,pred,prob,"
            "prompt_len_baseline,prompt_len_augmented\n",
        )
        for i in range(n):
            fp.write(
                f"{sample_ids_out[i]},{categories[i]},{labels_arr[i]},"
                f"{preds[i]},{probs[i]:.6f},"
                f"{prompt_lens_baseline[i]},{prompt_lens_augmented[i]}\n",
            )
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as fp:
        json.dump(metrics, fp, indent=2)

    # ── 9. Print summary.
    table = Table(title=f"Long-prompt OOD — {model_key} (k={filler_k})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("F1_macro", f"{f1_macro:.4f}")
    table.add_row("F1_no_tool", f"{f1_no_tool:.4f}")
    table.add_row("recall_no_tool", f"{recall_no_tool:.4f}")
    table.add_row("ROC AUC", f"{auc:.4f}")
    table.add_row(
        "prompt_len median (baseline → augmented)",
        f"{int(np.median(prompt_lens_baseline))} → "
        f"{int(np.median(prompt_lens_augmented))} "
        f"(×{metrics['length_growth_factor_median']:.2f})",
    )
    table.add_row("n_truncated", str(metrics["n_truncated"]))
    console.print(table)
    console.print(f"[green]Saved {csv_path}[/green]")
    console.print(f"[green]Saved {metrics_path}[/green]")


def main():
    parser = argparse.ArgumentParser(
        description="Long-prompt OOD ablation: deployability test for the "
                    "single-turn probe under realistic prompt-length expansion."
    )
    parser.add_argument(
        "--model-key", required=True, choices=list(BEST_LAYER.keys()),
    )
    parser.add_argument(
        "--filler-k", type=int, default=2,
        help="Number of (user, assistant_ack) filler pairs to prepend (default 2).",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output dir (default: results/phase2/long_prompt_ood/<model>_k<K>)",
    )
    parser.add_argument(
        "--bfcl-data",
        default="data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
    )
    parser.add_argument(
        "--splits", default="data/splits/bfcl_v4_splits.npz",
    )
    parser.add_argument(
        "--probes-dir", default="results/phase3/probes",
    )
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else Path(
        f"results/phase2/long_prompt_ood/{args.model_key}_k{args.filler_k}",
    )

    collect_long_prompts(
        model_key=args.model_key,
        filler_k=args.filler_k,
        output_dir=output_dir,
        bfcl_data_dir=Path(args.bfcl_data),
        splits_path=Path(args.splits),
        probes_dir=Path(args.probes_dir),
        max_length=args.max_length,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
