"""Prepare fine-tuning data from BFCL train split + Glaive negatives.

Uses the EXACT same train/val/test splits as probe training (from save_splits.py)
to ensure a fair comparison.

Output: JSONL files with chat-format messages ready for SFT.

Usage:
    # First save splits (if not already done)
    python scripts/save_splits.py \
        --h5 data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \
        --output data/splits/bfcl_v4_splits.npz

    # Then prepare fine-tune data
    python scripts/prepare_finetune_data.py \
        --splits data/splits/bfcl_v4_splits.npz \
        --seed 42 \
        --glaive-negatives 10000 \
        --output data/finetune/seed42
"""

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from rich.console import Console

console = Console()

BFCL_DATA = Path("data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")

CATEGORIES = [
    "simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance",
]


def load_bfcl_with_answers() -> dict[str, dict]:
    """Load all BFCL samples and ground truth, keyed by sample ID."""
    samples = {}
    for category in CATEGORIES:
        # Load questions
        q_path = BFCL_DATA / f"BFCL_v4_{category}.json"
        if not q_path.exists():
            continue
        with open(q_path) as f:
            entries = [json.loads(line) for line in f if line.strip()]

        # Load ground truth answers (if available)
        a_path = BFCL_DATA / "possible_answer" / f"BFCL_v4_{category}.json"
        answers = {}
        if a_path.exists():
            with open(a_path) as f:
                for line in f:
                    if line.strip():
                        entry = json.loads(line)
                        answers[entry["id"]] = entry.get("ground_truth", [])

        for entry in entries:
            sid = entry["id"]
            q = entry["question"]
            if isinstance(q, list) and q and isinstance(q[0], list):
                question_msgs = q[0]
            elif isinstance(q, list) and q and isinstance(q[0], dict):
                question_msgs = q
            else:
                question_msgs = [{"role": "user", "content": str(q)}]

            is_irrelevance = "irrelevance" in category or "relevance" in category

            samples[sid] = {
                "id": sid,
                "category": category,
                "question_msgs": question_msgs,
                "functions": entry.get("function", []),
                "ground_truth": answers.get(sid, []),
                "is_irrelevance": is_irrelevance,
            }

    return samples


def ground_truth_to_tool_call(gt: list[dict], functions: list[dict]) -> str:
    """Convert BFCL ground truth to a tool call JSON string.

    BFCL ground truth format: [{"func_name": {"param": [accepted_values]}}]
    We pick the first accepted value for each parameter.
    """
    calls = []
    for gt_entry in gt:
        for func_name, params in gt_entry.items():
            args = {}
            for param_name, accepted_values in params.items():
                # Pick first accepted value
                if accepted_values:
                    args[param_name] = accepted_values[0]
            calls.append({"name": func_name, "arguments": args})

    if len(calls) == 1:
        return json.dumps(calls[0])
    return json.dumps(calls)


def format_training_sample_sysprompt(
    question_msgs: list[dict],
    functions: list[dict],
    assistant_response: str,
) -> list[dict]:
    """Format as chat messages with tools in system prompt (for Llama)."""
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

    messages = [{"role": "system", "content": system}]
    messages.extend(question_msgs)
    messages.append({"role": "assistant", "content": assistant_response})
    return messages


def format_training_sample_native(
    question_msgs: list[dict],
    functions: list[dict],
    assistant_response: str,
) -> dict:
    """Format with native tools parameter (for Qwen).

    Returns dict with 'messages' and 'tools' keys.
    """
    messages = list(question_msgs)
    messages.append({"role": "assistant", "content": assistant_response})

    tools = None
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

    return {"messages": messages, "tools": tools}


def parse_glaive_tools(system_text: str) -> list[dict]:
    """Extract tool definitions from Glaive system prompt."""
    tools = []
    pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(pattern, system_text)
    for match in matches:
        try:
            obj = json.loads(match)
            if "name" in obj:
                tools.append(obj)
        except json.JSONDecodeError:
            continue
    return tools


def parse_glaive_query(chat_text: str) -> str:
    """Extract user query from Glaive chat."""
    if "USER:" in chat_text:
        after_user = chat_text.split("USER:", 1)[1]
        query = after_user.split("\n\nA:")[0].split("\nA:")[0].strip()
        return query
    return chat_text[:500]


REFUSAL_TEMPLATES = [
    "I don't have a suitable function available to help with that request.",
    ("None of the available functions are relevant to this query. "
     "I'd be happy to help you directly instead."),
    "The available tools don't match this request. Let me help you without using a function call.",
    "I cannot use any of the available functions for this task.",
    "This question doesn't require any of the available functions.",
]


def load_glaive_negatives(max_samples: int, seed: int) -> list[dict]:
    """Load Glaive negative examples (tools present but not called)."""
    rng = random.Random(seed)
    glaive = load_from_disk("data/raw/glaive")

    hard_negatives = []  # tools present, not called
    easy_negatives = []  # no tools

    for i in range(len(glaive)):
        s = glaive[i]
        sys_text = s["system"] or ""
        chat_text = s["chat"] or ""

        has_fn_def = "{" in sys_text and '"name"' in sys_text
        has_no_access = "no access to external functions" in sys_text.lower()
        has_call = "<functioncall>" in chat_text

        if has_fn_def and not has_call and not has_no_access:
            tools = parse_glaive_tools(sys_text)
            query = parse_glaive_query(chat_text)
            if tools and len(query) > 10:
                hard_negatives.append({
                    "query": query,
                    "functions": tools,
                    "source": "glaive_hard_neg",
                })
        elif has_no_access or not has_fn_def:
            query = parse_glaive_query(chat_text)
            if len(query) > 10:
                easy_negatives.append({
                    "query": query,
                    "functions": [],
                    "source": "glaive_easy_neg",
                })

    # Balance: half hard (tools present), half easy (no tools)
    n_hard = min(len(hard_negatives), max_samples // 2)
    n_easy = min(len(easy_negatives), max_samples - n_hard)

    rng.shuffle(hard_negatives)
    rng.shuffle(easy_negatives)

    selected = hard_negatives[:n_hard] + easy_negatives[:n_easy]
    rng.shuffle(selected)

    console.print(f"  Glaive negatives: {n_hard} hard + {n_easy} easy = {len(selected)}")
    return selected


def main():
    parser = argparse.ArgumentParser(description="Prepare fine-tuning data")
    parser.add_argument("--splits", required=True, help="Path to saved splits .npz")
    parser.add_argument("--seed", type=int, default=42, help="Which split seed to use")
    parser.add_argument("--glaive-negatives", type=int, default=10000,
                        help="Number of Glaive negative samples to add")
    parser.add_argument("--output", required=True, help="Output directory")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Load splits
    splits = np.load(args.splits, allow_pickle=True)
    sample_ids = splits["sample_ids"]
    train_idx = splits[f"train_{args.seed}"]
    val_idx = splits[f"val_{args.seed}"]
    test_idx = splits[f"test_{args.seed}"]
    console.print(f"[bold]Split seed {args.seed}:[/bold]")
    console.print(f"  train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    train_ids = set(sample_ids[train_idx])
    val_ids = set(sample_ids[val_idx])
    test_ids = set(sample_ids[test_idx])

    # Load BFCL data with ground truth
    bfcl = load_bfcl_with_answers()
    console.print(f"  BFCL total samples: {len(bfcl)}")

    # Build training examples from BFCL train split
    rng = random.Random(args.seed)
    train_samples = []
    val_samples = []

    for sid, sample in bfcl.items():
        if sample["is_irrelevance"]:
            # Irrelevance: model should refuse
            response = rng.choice(REFUSAL_TEMPLATES)
        elif sample["ground_truth"]:
            # Tool call: convert ground truth to call
            response = ground_truth_to_tool_call(
                sample["ground_truth"], sample["functions"]
            )
        else:
            # No ground truth available — skip
            continue

        entry = {
            "id": sid,
            "category": sample["category"],
            "question_msgs": sample["question_msgs"],
            "functions": sample["functions"],
            "response": response,
            "is_irrelevance": sample["is_irrelevance"],
            "source": "bfcl",
        }

        if sid in train_ids:
            train_samples.append(entry)
        elif sid in val_ids:
            val_samples.append(entry)
        # test_ids are never used for training

    console.print(f"  BFCL train samples: {len(train_samples)}")
    console.print(f"  BFCL val samples: {len(val_samples)}")

    # Add Glaive negatives to training set
    glaive_negs = load_glaive_negatives(args.glaive_negatives, args.seed)
    for neg in glaive_negs:
        response = rng.choice(REFUSAL_TEMPLATES)
        train_samples.append({
            "id": f"glaive_{neg['source']}",
            "category": neg["source"],
            "question_msgs": [{"role": "user", "content": neg["query"]}],
            "functions": neg["functions"],
            "response": response,
            "is_irrelevance": True,
            "source": neg["source"],
        })

    rng.shuffle(train_samples)

    # Save in both formats (sysprompt for Llama, native for Qwen)
    for fmt_name, fmt_fn in [("sysprompt", "sysprompt"), ("native", "native")]:
        for split_name, samples in [("train", train_samples), ("val", val_samples)]:
            out_path = output / f"{split_name}_{fmt_name}.jsonl"
            with open(out_path, "w") as f:
                for s in samples:
                    if fmt_name == "sysprompt":
                        messages = format_training_sample_sysprompt(
                            s["question_msgs"], s["functions"], s["response"],
                        )
                        f.write(json.dumps({"messages": messages}) + "\n")
                    else:
                        entry = format_training_sample_native(
                            s["question_msgs"], s["functions"], s["response"],
                        )
                        f.write(json.dumps(entry) + "\n")
            console.print(f"  Saved {len(samples)} → {out_path}")

    # Save test IDs for eval_finetune.py to use
    test_id_path = output / "test_ids.json"
    with open(test_id_path, "w") as f:
        json.dump(sorted(test_ids), f)

    # Stats
    n_tool = sum(1 for s in train_samples if not s["is_irrelevance"])
    n_no_tool = sum(1 for s in train_samples if s["is_irrelevance"])
    n_bfcl = sum(1 for s in train_samples if s["source"] == "bfcl")
    n_glaive = len(train_samples) - n_bfcl

    meta = {
        "seed": args.seed,
        "train_total": len(train_samples),
        "train_tool_call": n_tool,
        "train_no_tool": n_no_tool,
        "train_bfcl": n_bfcl,
        "train_glaive": n_glaive,
        "val_total": len(val_samples),
        "test_ids_count": len(test_ids),
    }
    with open(output / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    console.print("\n[green]Done![/green]")
    console.print(f"  Train: {len(train_samples)} ({n_tool} tool + {n_no_tool} no_tool)")
    console.print(f"  Val: {len(val_samples)}")
    console.print(f"  Sources: {n_bfcl} BFCL + {n_glaive} Glaive")


if __name__ == "__main__":
    main()
