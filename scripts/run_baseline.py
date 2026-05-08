"""Run BFCL v4 baseline evaluation using HF transformers directly.

Generates responses and evaluates against ground truth answers.

Usage:
    python scripts/run_baseline.py \
        --model meta-llama/Llama-3.2-3B-Instruct \
        --bfcl-dir data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval \
        --categories simple_python multiple parallel irrelevance \
        --output results/baseline/llama-3.2-3b
"""

import argparse
import json
import time
from pathlib import Path

import torch
from rich.console import Console
from rich.progress import track
from transformers import AutoModelForCausalLM, AutoTokenizer

console = Console()

# BFCL v4 category → file mapping
CATEGORY_FILES = {
    "simple_python": "BFCL_v4_simple_python",
    "simple_java": "BFCL_v4_simple_java",
    "simple_javascript": "BFCL_v4_simple_javascript",
    "multiple": "BFCL_v4_multiple",
    "parallel": "BFCL_v4_parallel",
    "parallel_multiple": "BFCL_v4_parallel_multiple",
    "irrelevance": "BFCL_v4_irrelevance",
    "live_simple": "BFCL_v4_live_simple",
    "live_multiple": "BFCL_v4_live_multiple",
    "live_parallel": "BFCL_v4_live_parallel",
    "live_parallel_multiple": "BFCL_v4_live_parallel_multiple",
    "live_relevance": "BFCL_v4_live_relevance",
    "live_irrelevance": "BFCL_v4_live_irrelevance",
}


def load_bfcl_test(bfcl_dir: Path, category: str) -> list[dict]:
    """Load BFCL v4 test data for a category."""
    file_stem = CATEGORY_FILES.get(category, f"BFCL_v4_{category}")
    path = bfcl_dir / "data" / f"{file_stem}.json"
    if not path.exists():
        console.print(f"[red]Not found: {path}[/red]")
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_bfcl_answers(bfcl_dir: Path, category: str) -> dict[str, list]:
    """Load ground truth answers keyed by id."""
    file_stem = CATEGORY_FILES.get(category, f"BFCL_v4_{category}")
    path = bfcl_dir / "data" / "possible_answer" / f"{file_stem}.json"
    if not path.exists():
        return {}
    answers = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                answers[entry["id"]] = entry.get("ground_truth", [])
    return answers


def extract_question(entry: dict) -> list[dict]:
    """Extract chat messages from BFCL question field.

    BFCL v4 format:
    - Most categories: question = [{"role": "user", "content": "..."}]
    - Irrelevance: question = [[{"role": "user", "content": "..."}]]
    """
    q = entry["question"]
    if isinstance(q, list) and len(q) > 0:
        if isinstance(q[0], list):
            # Nested list (irrelevance format) — take first
            return q[0]
        if isinstance(q[0], dict):
            return q
    return [{"role": "user", "content": str(q)}]


def format_prompt(entry: dict, tokenizer, use_native_tools: bool = False) -> str:
    """Format a BFCL v4 test entry into model prompt with tool definitions."""
    messages_from_data = extract_question(entry)
    functions = entry.get("function", [])

    if use_native_tools:
        # Use tokenizer's native tool calling template (e.g. Qwen)
        tools_native = [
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
            messages_from_data, tools=tools_native, tokenize=False, add_generation_prompt=True,
        )

    # Fallback: put tool definitions in system prompt
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with access to the following functions. "
                "Call a function by responding with a JSON object: "
                '{{"name": "function_name", "arguments": {{...}}}}. '
                "If no function is relevant, respond normally without calling any.\n\n"
                f"Available functions:\n{json.dumps(functions, indent=2)}"
            ),
        },
    ] + messages_from_data

    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def run_evaluation(
    model_name: str,
    bfcl_dir: str,
    categories: list[str],
    output_dir: str,
    max_new_tokens: int,
    native_tools: bool = False,
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    bfcl_path = Path(bfcl_dir)

    console.print(f"[bold]Loading model: {model_name}[/bold]")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()

    console.print(
        f"Model loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB / "
        f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB"
    )

    results_summary = {}

    for category in categories:
        console.print(f"\n[bold cyan]━━━ {category} ━━━[/bold cyan]")
        test_data = load_bfcl_test(bfcl_path, category)
        if not test_data:
            continue

        ground_truth = load_bfcl_answers(bfcl_path, category)
        console.print(f"  Samples: {len(test_data)}, Ground truth: {len(ground_truth)}")

        responses = []
        latencies = []

        for entry in track(test_data, description=f"  {category}"):
            prompt = format_prompt(entry, tokenizer, use_native_tools=native_tools)
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=4096,
            ).to("cuda")

            t0 = time.perf_counter()
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )
            t1 = time.perf_counter()

            new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
            response_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

            responses.append({
                "id": entry.get("id", ""),
                "response": response_text,
                "latency_ms": round((t1 - t0) * 1000, 1),
                "num_tokens": len(new_tokens),
            })
            latencies.append(t1 - t0)

        # Save responses
        out_file = output_path / f"{category}_responses.json"
        with open(out_file, "w") as f:
            json.dump(responses, f, indent=2)

        avg_lat = sum(latencies) / len(latencies) if latencies else 0
        median_lat = sorted(latencies)[len(latencies) // 2] if latencies else 0
        tokens_per_sec = (
            sum(r["num_tokens"] for r in responses) / sum(latencies) if latencies else 0
        )

        results_summary[category] = {
            "num_samples": len(test_data),
            "avg_latency_ms": round(avg_lat * 1000, 1),
            "median_latency_ms": round(median_lat * 1000, 1),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "total_time_s": round(sum(latencies), 1),
        }
        console.print(f"  Saved {len(responses)} responses → {out_file}")
        console.print(
            f"  Avg: {avg_lat*1000:.0f}ms | Median: {median_lat*1000:.0f}ms "
            f"| {tokens_per_sec:.0f} tok/s"
        )

    # Save summary
    summary_file = output_path / "run_summary.json"
    summary = {
        "model": model_name,
        "device": torch.cuda.get_device_name(0),
        "dtype": "bfloat16",
        "categories": results_summary,
    }
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    console.print(f"\n[green]Summary → {summary_file}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Run BFCL v4 baseline evaluation")
    parser.add_argument("--model", required=True, help="HF model name or local path")
    parser.add_argument(
        "--bfcl-dir", required=True,
        help="Path to bfcl_eval directory (contains data/ subfolder)",
    )
    parser.add_argument(
        "--categories", nargs="+",
        default=["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"],
        help="BFCL categories to evaluate",
    )
    parser.add_argument("--output", required=True, help="Output directory for results")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--native-tools", action="store_true",
        help="Use tokenizer's native tool calling template (recommended for Qwen)",
    )
    args = parser.parse_args()

    run_evaluation(
        model_name=args.model,
        bfcl_dir=args.bfcl_dir,
        categories=args.categories,
        output_dir=args.output,
        max_new_tokens=args.max_new_tokens,
        native_tools=args.native_tools,
    )


if __name__ == "__main__":
    main()
