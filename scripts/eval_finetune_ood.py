"""[Exploratory] LoRA-merged FT model on NVIDIA When2Call.

This is an exploratory evaluation kept for reference; results land in
`results/exploratory/ft_ood/` and are NOT included in the headline
numbers (see `results/exploratory/README.md`).

Counterpart to `scripts/eval_ood.py`. Same caveat applies: When2Call is
BFCL v2 Live derived; without a prompt/paraphrase overlap check against
the BFCL v4 Live training pool, this is a near-distribution sanity
check, not OOD generalization.

Pipeline:
  1. Load tokenizer + base model + LoRA adapter (PEFT merge_and_unload)
  2. Load When2Call MCQ split with all three label mappings
  3. Generate response for each sample (greedy, max_new_tokens=512)
  4. Classify via the same regex/JSON parser as eval_finetune.py
  5. Compute metrics (F1_macro, recall_no_tool, precision_no_tool, AUC where
     possible) under each mapping; also report parser-breakdown.

Usage:
    python scripts/eval_finetune_ood.py \\
        --model meta-llama/Llama-3.2-3B-Instruct \\
        --adapter models/llama-3.2-3b-lora/adapter \\
        --format sysprompt \\
        --output results/phase2/ft_ood/llama-3.2-3b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from rich.console import Console
from rich.progress import track
from rich.table import Table
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse helpers from sibling scripts so the parser + format code is single-source.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.eval_finetune import (  # noqa: E402
    classify_response,
    format_prompt_native,
    format_prompt_sysprompt,
)
from scripts.eval_ood import load_when2call  # noqa: E402

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Evaluate FT model on When2Call OOD")
    parser.add_argument("--model", required=True, help="Base HF model id")
    parser.add_argument("--adapter", default=None, help="LoRA adapter path (None = base model)")
    parser.add_argument("--format", choices=["sysprompt", "native"], default="sysprompt")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Optional cap (smoke testing); default uses full benchmark")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # Load benchmark with default mapping (we'll re-derive labels under each
    # mapping after generation; the response itself depends only on the prompt).
    console.print("[bold]Loading When2Call (default mapping for sample list)[/bold]")
    samples_default = load_when2call(label_mapping="default")
    if args.max_samples:
        samples_default = samples_default[: args.max_samples]
    console.print(f"  N samples: {len(samples_default)}")

    # Re-load under rfi_as_tool to grab original_label for each sample (we need
    # it later to re-derive labels per mapping). Default already has it, but be
    # explicit.
    sample_metadata = [
        {
            "original_label": s["original_label"],
            "source": s["source"],
            "question_msgs": s["question_msgs"],
            "functions": s["functions"],
        }
        for s in samples_default
    ]

    # Load model + adapter
    console.print(f"\n[bold]Loading model: {args.model}[/bold]")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda",
    )
    if args.adapter:
        console.print(f"  Loading LoRA adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.eval()
    console.print(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    format_fn = format_prompt_native if args.format == "native" else format_prompt_sysprompt

    # eval_finetune.py format_prompt_* expect a sample dict with `question_msgs`
    # and `functions` keys, which we already have on sample_metadata.
    responses = []
    latencies = []
    # Warmup
    if sample_metadata:
        warm = format_fn(sample_metadata[0], tokenizer)
        wi = tokenizer(warm, return_tensors="pt", truncation=True, max_length=4096).to("cuda")
        for _ in range(3):
            with torch.no_grad():
                _ = model.generate(**wi, max_new_tokens=4)
            torch.cuda.synchronize()

    for s in track(sample_metadata, description="Generating..."):
        prompt = format_fn(s, tokenizer)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=4096).to("cuda")
        torch.cuda.synchronize()
        t_gen0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        t_gen1 = time.perf_counter()
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        pred, parse_reason = classify_response(text)
        responses.append({
            "original_label": s["original_label"],
            "source": s["source"],
            "pred": int(pred),
            "parse_reason": parse_reason,
            "response": text[:500],
            "latency_full_ms": round((t1 - t0) * 1000, 1),
            "latency_gen_ms": round((t_gen1 - t_gen0) * 1000, 1),
            "num_new_tokens": int(len(new_tokens)),
        })
        latencies.append(t1 - t0)

    # Save raw responses
    with open(out / "responses.json", "w") as f:
        json.dump(responses, f, indent=2)

    # Compute metrics under three label mappings
    mapping_metrics = {}

    def _label_for_mapping(orig: str, mapping: str):
        if mapping == "default":
            return 1 if orig == "tool_call" else 0
        if mapping == "rfi_as_tool":
            if orig in ("tool_call", "request_for_info"):
                return 1
            return 0
        if mapping == "rfi_excluded":
            if orig == "tool_call":
                return 1
            if orig == "cannot_answer":
                return 0
            return None
        raise ValueError(mapping)

    for mapping in ("default", "rfi_as_tool", "rfi_excluded"):
        labels = []
        preds = []
        reasons = []
        for r in responses:
            y = _label_for_mapping(r["original_label"], mapping)
            if y is None:
                continue
            labels.append(y)
            preds.append(r["pred"])
            reasons.append(r["parse_reason"])
        labels = np.array(labels)
        preds = np.array(preds)
        reasons = np.array(reasons)
        n = len(labels)
        if n == 0:
            mapping_metrics[mapping] = {"n": 0}
            continue
        # Parser-bound robustness: if every "ambiguous_default_no_tool" response
        # were instead classified as tool_call, what's the F1? Mirrors the same
        # check in eval_finetune.py so ID/OOD reporting is symmetric.
        ambig_mask = reasons == "ambiguous_default_no_tool"
        flipped = preds.copy()
        flipped[ambig_mask] = 1 - flipped[ambig_mask]
        m = {
            "n": int(n),
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "f1_tool": round(float(f1_score(labels, preds, zero_division=0)), 4),
            "f1_no_tool": round(float(f1_score(labels, preds, pos_label=0, zero_division=0)), 4),
            "f1_macro": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
            "f1_macro_if_ambiguous_flipped": round(float(
                f1_score(labels, flipped, average="macro", zero_division=0)
            ), 4),
            "n_ambiguous_default": int(ambig_mask.sum()),
            "rate_ambiguous_default": round(float(ambig_mask.mean()), 4),
            "recall_no_tool": round(
                float(recall_score(labels, preds, pos_label=0, zero_division=0)), 4
            ),
            "precision_no_tool": round(
                float(precision_score(labels, preds, pos_label=0, zero_division=0)), 4
            ),
            "recall_tool": round(float(recall_score(labels, preds, zero_division=0)), 4),
            "precision_tool": round(float(precision_score(labels, preds, zero_division=0)), 4),
            "n_tool": int((labels == 1).sum()),
            "n_no_tool": int((labels == 0).sum()),
        }
        mapping_metrics[mapping] = m

    # Per original-label breakdown
    per_orig = {}
    for orig in ("tool_call", "cannot_answer", "request_for_info"):
        subset = [r for r in responses if r["original_label"] == orig]
        if subset:
            preds = np.array([r["pred"] for r in subset])
            per_orig[orig] = {
                "n": len(subset),
                "p_tool": round(float(preds.mean()), 4),
                "n_pred_tool": int(preds.sum()),
                "n_pred_no_tool": int((preds == 0).sum()),
            }

    # Parser breakdown
    parser_breakdown = {}
    reason_counts = Counter(r["parse_reason"] for r in responses)
    for reason, c in reason_counts.items():
        parser_breakdown[reason] = {"n": int(c), "rate": round(c / len(responses), 4)}

    # Latency stats
    lat = np.array(latencies) * 1000
    latency_stats = {
        "mean_ms": round(float(lat.mean()), 1),
        "median_ms": round(float(np.median(lat)), 1),
        "p95_ms": round(float(np.percentile(lat, 95)), 1),
        "n": int(len(lat)),
    }

    # Print summary
    table = Table(title=f"FT on When2Call: {args.model} (adapter={args.adapter or 'none'})")
    table.add_column("Mapping")
    table.add_column("N", justify="right")
    table.add_column("F1 macro", justify="right")
    table.add_column("F1 no_tool", justify="right")
    table.add_column("Recall no_tool", justify="right")
    table.add_column("Prec no_tool", justify="right")
    for mapping in ("default", "rfi_as_tool", "rfi_excluded"):
        m = mapping_metrics[mapping]
        if m.get("n", 0) == 0:
            continue
        table.add_row(
            mapping, str(m["n"]),
            f"{m['f1_macro']:.4f}",
            f"{m['f1_no_tool']:.4f}",
            f"{m['recall_no_tool']:.4f}",
            f"{m['precision_no_tool']:.4f}",
        )
    console.print(table)

    p_table = Table(title="Per Original Label")
    p_table.add_column("Original")
    p_table.add_column("N", justify="right")
    p_table.add_column("P(tool)", justify="right")
    for orig, info in per_orig.items():
        p_table.add_row(orig, str(info["n"]), f"{info['p_tool']:.4f}")
    console.print(p_table)

    parser_table = Table(title="Parser Breakdown")
    parser_table.add_column("Reason")
    parser_table.add_column("N", justify="right")
    parser_table.add_column("Rate", justify="right")
    for reason, info in sorted(parser_breakdown.items(), key=lambda x: -x[1]["n"]):
        style = "yellow" if reason == "ambiguous_default_no_tool" else ""
        parser_table.add_row(reason, str(info["n"]), f"{info['rate']:.4f}", style=style)
    console.print(parser_table)

    # Save metrics
    results = {
        "model": args.model,
        "adapter": args.adapter,
        "format": args.format,
        "n_total": len(responses),
        "metrics_by_mapping": mapping_metrics,
        "per_original_label": per_orig,
        "parser_breakdown": parser_breakdown,
        "latency": latency_stats,
        "method_note": (
            "FT on When2Call OOD: LoRA-merged model generates response per sample, "
            "regex/JSON parser binarizes to (tool=1, no_tool=0). Three label "
            "mappings as in eval_ood.py for parity with probe-OOD comparison."
        ),
    }
    with open(out / "ft_ood_results.json", "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\n[green]Saved {out}/ft_ood_results.json + responses.json[/green]")


if __name__ == "__main__":
    main()
