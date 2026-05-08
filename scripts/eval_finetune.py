"""Evaluate fine-tuned LoRA models on the EXACT same BFCL test split as probes.

Generates responses, classifies tool calls vs refusals, and computes metrics
that are directly comparable with probe results.

Usage:
    python scripts/eval_finetune.py \
        --model meta-llama/Llama-3.2-3B-Instruct \
        --adapter models/llama-3.2-3b-lora/adapter \
        --data-dir data/finetune/seed42 \
        --format sysprompt \
        --output results/phase2/finetune/llama-3.2-3b

    python scripts/eval_finetune.py \
        --model Qwen/Qwen2.5-3B-Instruct \
        --adapter models/qwen2.5-3b-lora/adapter \
        --data-dir data/finetune/seed42 \
        --format native \
        --output results/phase2/finetune/qwen2.5-3b
"""

import argparse
import json
import re
import time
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

console = Console()

BFCL_DATA = Path("data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")

CATEGORIES = [
    "simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance",
]


def load_bfcl_test_samples(test_ids: set[str]) -> list[dict]:
    """Load BFCL samples that belong to the test set."""
    samples = []
    for category in CATEGORIES:
        q_path = BFCL_DATA / f"BFCL_v4_{category}.json"
        if not q_path.exists():
            continue
        with open(q_path) as f:
            entries = [json.loads(line) for line in f if line.strip()]
        for entry in entries:
            if entry["id"] in test_ids:
                q = entry["question"]
                if isinstance(q, list) and q and isinstance(q[0], list):
                    question_msgs = q[0]
                elif isinstance(q, list) and q and isinstance(q[0], dict):
                    question_msgs = q
                else:
                    question_msgs = [{"role": "user", "content": str(q)}]

                is_irrelevance = "irrelevance" in category or "relevance" in category
                samples.append({
                    "id": entry["id"],
                    "category": category,
                    "question_msgs": question_msgs,
                    "functions": entry.get("function", []),
                    "is_irrelevance": is_irrelevance,
                    "label": 0 if is_irrelevance else 1,  # 0=no_tool, 1=tool_needed
                })
    return samples


def format_prompt_sysprompt(sample: dict, tokenizer) -> str:
    """Format with tools in system prompt."""
    functions = sample["functions"]
    if functions:
        system = (
            "You are a helpful assistant with access to the following functions. "
            'Call a function by responding with a JSON object: '
            '{"name": "function_name", "arguments": {...}}. '
            "If no function is relevant, respond normally.\n\n"
            f"Available functions:\n{json.dumps(functions, indent=2)}"
        )
    else:
        system = "You are a helpful assistant."

    messages = [{"role": "system", "content": system}] + sample["question_msgs"]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_prompt_native(sample: dict, tokenizer) -> str:
    """Format with tokenizer's native tools parameter."""
    functions = sample["functions"]
    if functions:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                },
            }
            for fn in functions
        ]
        return tokenizer.apply_chat_template(
            sample["question_msgs"], tools=tools, tokenize=False, add_generation_prompt=True,
        )
    else:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."}
        ] + sample["question_msgs"]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )


TOOL_CALL_PATTERNS = [
    r'\{\s*"name"\s*:', r'\{\s*"function"\s*:',
    r'\[\s*\{\s*"name"\s*:', r'<tool_call>',
    r'<\|tool_call\|>',
    # Native-language tool-call attempts (covers base-model outputs)
    r"(?i)\b(call|invoke|use|using|execute|will\s+call|let\s+me\s+call)\b.*\bfunction\b",
    r"(?i)\b(call|invoke|use|using|execute)\b\s+the?\s+`?[a-zA-Z_][a-zA-Z0-9_]+`?\s*\(",
    # Tag/markup variants
    r"<function_call>", r"<functions>", r"```json\s*\{",
]

REFUSAL_PATTERNS = [
    r"don't have.*function", r"no.*suitable.*function",
    r"none of the.*function", r"cannot.*function",
    r"doesn't require.*function", r"not.*relevant.*function",
    r"available tools don't", r"available functions.*not",
    # Broader refusal/clarification patterns
    r"i\s+(?:cannot|can't|am\s+unable\s+to)\s+help",
    r"i'?m\s+(?:sorry|afraid)",
    r"i\s+don'?t\s+(?:have|know|see)\s+(?:a|any|the)?\s*(?:tool|function|api)",
    r"no\s+(?:tool|function|api)\s+(?:is|are)?\s*(?:available|relevant|appropriate|needed)",
    r"could\s+you\s+(?:please\s+)?(?:provide|clarify|specify)",  # request_for_info-style
    r"please\s+(?:provide|clarify|specify)",
]


def classify_response(response: str) -> tuple[int, str]:
    """Classify response as tool call (1), refusal/no-tool (0), or ambiguous.

    Returns (label, reason). Label is the binarized prediction (0 or 1) used
    for metric computation; reason is one of {"json_call", "natural_call",
    "refusal", "json_parsed_call", "ambiguous_default_no_tool"} for transparency.

    Note: ambiguous responses are still binarized to 0 to keep metric
    computation identical to prior runs, but the count is logged so that the
    quantitative gap between models is interpretable.
    """
    text = response.strip()
    if not text:
        return 0, "empty"

    # 1. Structured tool-call markup (most specific first)
    for pattern in TOOL_CALL_PATTERNS[:5]:  # JSON / tag forms
        if re.search(pattern, text):
            return 1, "json_call"

    # 2. Try to parse as JSON early — strict tool call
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

    # 3. Explicit refusal patterns (cover natural-language no_tool replies)
    for pattern in REFUSAL_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return 0, "refusal"

    # 4. Natural-language tool-call attempts (catches base-model garbled output)
    for pattern in TOOL_CALL_PATTERNS[5:]:
        if re.search(pattern, text):
            return 1, "natural_call"

    # 5. No structured signal at all → ambiguous; conservatively assume no_tool
    # but log so we can quantify the parser's guess rate
    return 0, "ambiguous_default_no_tool"


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model on BFCL test split")
    parser.add_argument("--model", required=True, help="Base HF model name")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter (None=base model)")
    parser.add_argument("--data-dir", required=True, help="Fine-tune data dir (has test_ids.json)")
    parser.add_argument("--format", choices=["sysprompt", "native"], default="sysprompt")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--num-latency-runs", type=int, default=3,
                        help="Number of full eval passes for latency measurement")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    # Load test IDs
    with open(data_dir / "test_ids.json") as f:
        test_ids = set(json.load(f))
    console.print(f"[bold]Test IDs: {len(test_ids)}[/bold]")

    # Load test samples from BFCL
    samples = load_bfcl_test_samples(test_ids)
    console.print(f"  Loaded {len(samples)} test samples")
    n_tool = sum(1 for s in samples if s["label"] == 1)
    n_no_tool = sum(1 for s in samples if s["label"] == 0)
    console.print(f"  Labels: {n_tool} tool_needed, {n_no_tool} no_tool")

    # Load model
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
    console.print(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    format_fn = format_prompt_native if args.format == "native" else format_prompt_sysprompt

    # Generate responses with latency tracking.
    # Two timers are recorded per sample for transparency:
    #   - latency_full_ms: tokenize + generate + decode (end-to-end pipeline,
    #     directly comparable with probe pipeline that also includes tokenize +
    #     forward + linear).
    #   - latency_generate_ms: generate-only (prior reporting basis).
    # Warmup is run multiple times before the first measurement; per-sample
    # synchronisation guards against async-CUDA bias.
    all_latencies_full = []
    all_latencies_gen = []
    responses = []

    # Multi-iteration warmup before any measurement (eval mode, deterministic)
    if samples:
        warm_prompt = format_fn(samples[0], tokenizer)
        warm_inputs = tokenizer(
            warm_prompt, return_tensors="pt", truncation=True, max_length=4096,
        ).to("cuda")
        for _ in range(3):
            with torch.no_grad():
                _ = model.generate(**warm_inputs, max_new_tokens=4)
            torch.cuda.synchronize()

    for sample in track(samples, description="Generating..."):
        prompt = format_fn(sample, tokenizer)

        # Full-pipeline timer starts BEFORE tokenisation so the number is
        # apples-to-apples with the probe pipeline (which also pays tokenise
        # cost). The generate-only timer is preserved for backward comparison.
        torch.cuda.synchronize()
        t_full_start = time.perf_counter()
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=4096,
        ).to("cuda")
        torch.cuda.synchronize()
        t_gen_start = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        torch.cuda.synchronize()
        t_gen_end = time.perf_counter()

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        response_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        torch.cuda.synchronize()
        t_full_end = time.perf_counter()

        latency_full_ms = (t_full_end - t_full_start) * 1000
        latency_gen_ms = (t_gen_end - t_gen_start) * 1000
        all_latencies_full.append(latency_full_ms)
        all_latencies_gen.append(latency_gen_ms)

        pred, parse_reason = classify_response(response_text)
        responses.append({
            "id": sample["id"],
            "category": sample["category"],
            "label": sample["label"],
            "pred": pred,
            "parse_reason": parse_reason,
            "response": response_text[:500],  # truncate for storage
            "latency_full_ms": round(latency_full_ms, 1),
            "latency_generate_ms": round(latency_gen_ms, 1),
            "num_tokens": len(new_tokens),
        })

    # Compute metrics
    labels = np.array([r["label"] for r in responses])
    preds = np.array([r["pred"] for r in responses])

    # Parser breakdown — surface the share of responses the parser had to
    # default-guess, so quantitative comparisons are interpretable.
    from collections import Counter
    reason_counts = Counter(r["parse_reason"] for r in responses)
    n_total = len(responses)
    parser_breakdown = {
        reason: {"n": int(c), "rate": round(c / n_total, 4)}
        for reason, c in reason_counts.items()
    }
    n_ambiguous = reason_counts.get("ambiguous_default_no_tool", 0)
    ambiguous_rate = n_ambiguous / max(n_total, 1)

    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "f1_tool": f1_score(labels, preds, zero_division=0),
        "f1_no_tool": f1_score(labels, preds, pos_label=0, zero_division=0),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "recall_no_tool": recall_score(labels, preds, pos_label=0, zero_division=0),
        "precision_no_tool": precision_score(labels, preds, pos_label=0, zero_division=0),
        "recall_tool": recall_score(labels, preds, zero_division=0),
        "precision_tool": precision_score(labels, preds, zero_division=0),
        "n_total": len(labels),
        "n_tool": int(n_tool),
        "n_no_tool": int(n_no_tool),
        "ambiguous_default_count": int(n_ambiguous),
        "ambiguous_default_rate": round(ambiguous_rate, 4),
    }

    # Robustness check: if a non-trivial share is parser-defaulted, also report
    # F1 with ambiguous samples flipped (worst-case bound).
    if n_ambiguous > 0:
        preds_flipped = preds.copy()
        amb_mask = np.array([r["parse_reason"] == "ambiguous_default_no_tool" for r in responses])
        preds_flipped[amb_mask] = 1 - preds_flipped[amb_mask]
        metrics["f1_macro_if_ambiguous_flipped"] = round(float(
            f1_score(labels, preds_flipped, average="macro", zero_division=0)
        ), 4)

    # Latency stats — two timers reported separately so the comparison with
    # the probe pipeline is unambiguous. `latency_full_pipeline` is the basis
    # for the headline end-to-end speedup vs probe; `latency_generate_only`
    # is preserved for backward comparison with prior reports.
    def _stats(arr):
        a = np.array(arr)
        return {
            "mean_ms": round(float(a.mean()), 1),
            "std_ms": round(float(a.std()), 1),
            "median_ms": round(float(np.median(a)), 1),
            "p95_ms": round(float(np.percentile(a, 95)), 1),
            "p99_ms": round(float(np.percentile(a, 99)), 1),
            "total_s": round(float(a.sum() / 1000), 1),
            "n": int(len(a)),
        }

    latency_stats_full = _stats(all_latencies_full)
    latency_stats_gen = _stats(all_latencies_gen)

    # Per-category breakdown
    cat_metrics = {}
    for cat in sorted(set(r["category"] for r in responses)):
        cat_labels = np.array([r["label"] for r in responses if r["category"] == cat])
        cat_preds = np.array([r["pred"] for r in responses if r["category"] == cat])
        cat_correct = (cat_labels == cat_preds).sum()
        cat_metrics[cat] = {
            "n": len(cat_labels),
            "accuracy": round(float(cat_correct / len(cat_labels)), 4),
            "expected_label": "no_tool" if "irrelevance" in cat else "tool_needed",
        }

    # Print results
    table = Table(title=f"Fine-tuned Evaluation: {args.model}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    for k, v in metrics.items():
        if isinstance(v, float):
            table.add_row(k, f"{v:.4f}")
        else:
            table.add_row(k, str(v))

    table.add_row("", "")
    for k, v in latency_stats_full.items():
        table.add_row(f"latency_full_{k}", str(v))
    table.add_row("", "")
    for k, v in latency_stats_gen.items():
        table.add_row(f"latency_gen_{k}", str(v))

    console.print(table)

    # Surface parser breakdown so reviewer sees what the regex-judge actually saw
    parser_table = Table(title="Parser breakdown (regex-judge transparency)")
    parser_table.add_column("Reason")
    parser_table.add_column("N")
    parser_table.add_column("Rate")
    for reason, info in sorted(parser_breakdown.items(), key=lambda x: -x[1]["n"]):
        style = "yellow" if reason == "ambiguous_default_no_tool" else ""
        parser_table.add_row(reason, str(info["n"]), f"{info['rate']:.3f}", style=style)
    console.print(parser_table)
    if ambiguous_rate > 0.05:
        console.print(
            f"  [yellow]Warning: {ambiguous_rate*100:.1f}% of responses were "
            f"ambiguous (defaulted to no_tool). Quantitative gap with probe "
            f"may be parser-mediated. See 'f1_macro_if_ambiguous_flipped' for "
            f"worst-case bound.[/yellow]"
        )

    # Per-category table
    cat_table = Table(title="Per-Category Accuracy")
    cat_table.add_column("Category")
    cat_table.add_column("N")
    cat_table.add_column("Accuracy")
    cat_table.add_column("Label")

    for cat in sorted(cat_metrics.keys()):
        m = cat_metrics[cat]
        style = "yellow" if m["accuracy"] < 0.9 else ""
        cat_table.add_row(cat, str(m["n"]), f"{m['accuracy']:.3f}", m["expected_label"],
                          style=style)
    console.print(cat_table)

    # Save everything
    with open(output / "responses.json", "w") as f:
        json.dump(responses, f, indent=2)

    results = {
        "model": args.model,
        "adapter": args.adapter,
        "format": args.format,
        "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
        "parser_breakdown": parser_breakdown,
        "latency": latency_stats_full,  # canonical (tokenize + generate + decode)
        "latency_full_pipeline": latency_stats_full,
        "latency_generate_only": latency_stats_gen,
        "latency_note": (
            "latency_full_pipeline includes tokenize + generate + decode "
            "(end-to-end, apples-to-apples with probe pipeline). "
            "latency_generate_only excludes tokenize/decode (prior reporting basis)."
        ),
        "per_category": cat_metrics,
    }
    with open(output / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    console.print(f"\n[green]Results saved to {output}/[/green]")


if __name__ == "__main__":
    main()
