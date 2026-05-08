"""Prepare a mixed dataset with both positive (tool call) and negative (no tool call) examples.

Combines:
- xLAM: all positive (tool called) — 60k samples
- Glaive "tools + not called": negative with tools present — 15k samples
- Glaive "no tools": negative without tools — subsample

Output: a unified dataset on disk with consistent format for hidden states extraction.

Usage:
    python scripts/prepare_mixed_dataset.py \
        --output data/processed/mixed \
        --max-negatives 20000 \
        --seed 42
"""

import argparse
import json
import re
from pathlib import Path

from datasets import Dataset, load_from_disk
from rich.console import Console

console = Console()


def parse_glaive_tools(system_text: str) -> list[dict]:
    """Extract tool definitions from Glaive system prompt."""
    # Glaive format: SYSTEM: ... {json} ... possibly multiple
    tools = []
    # Find JSON objects in system text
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
    # Format: USER: <query>\n\nA: <response>...
    if "USER:" in chat_text:
        after_user = chat_text.split("USER:", 1)[1]
        # Take text until first \n\n or A:
        query = after_user.split("\n\nA:")[0].split("\nA:")[0].strip()
        return query
    return chat_text[:500]


def main():
    parser = argparse.ArgumentParser(description="Prepare mixed positive/negative dataset")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--max-negatives", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load xLAM (all positive)
    console.print("[bold]Loading xLAM...[/bold]")
    xlam = load_from_disk("data/raw/xlam")
    console.print(f"  xLAM: {len(xlam)} samples (all positive)")

    # Load Glaive
    console.print("[bold]Loading Glaive...[/bold]")
    glaive = load_from_disk("data/raw/glaive")

    # Classify Glaive samples
    negative_with_tools = []
    negative_no_tools = []

    for i in range(len(glaive)):
        s = glaive[i]
        sys_text = s["system"] or ""
        chat_text = s["chat"] or ""

        has_fn_def = "{" in sys_text and '"name"' in sys_text
        has_no_access = "no access to external functions" in sys_text.lower()
        has_call = "<functioncall>" in chat_text

        if has_no_access or not has_fn_def:
            negative_no_tools.append(i)
        elif not has_call:
            negative_with_tools.append(i)

    console.print(f"  Glaive negatives with tools: {len(negative_with_tools)}")
    console.print(f"  Glaive negatives no tools: {len(negative_no_tools)}")

    # Build unified dataset
    import random
    random.seed(args.seed)

    records = []

    # Add all xLAM as positives
    for i in range(len(xlam)):
        s = xlam[i]
        tools = s["tools"]
        if isinstance(tools, str):
            tools_parsed = json.loads(tools)
        else:
            tools_parsed = tools

        answers = s["answers"]
        if isinstance(answers, str):
            answers_parsed = json.loads(answers)
        else:
            answers_parsed = answers

        tool_names = [t.get("name", "") for t in tools_parsed]
        called = (
            [a.get("name", "") for a in answers_parsed]
            if isinstance(answers_parsed, list)
            else []
        )

        records.append({
            "query": s["query"],
            "tools": json.dumps(tools_parsed),
            "tool_names": json.dumps(tool_names),
            "called_tools": json.dumps(called),
            "has_tool_call": True,
            "source": "xlam",
        })

    # Add Glaive negatives (with tools — most valuable)
    random.shuffle(negative_with_tools)
    n_neg_tools = min(len(negative_with_tools), args.max_negatives)
    for idx in negative_with_tools[:n_neg_tools]:
        s = glaive[idx]
        tools = parse_glaive_tools(s["system"])
        query = parse_glaive_query(s["chat"])
        tool_names = [t.get("name", "") for t in tools]

        records.append({
            "query": query,
            "tools": json.dumps(tools),
            "tool_names": json.dumps(tool_names),
            "called_tools": json.dumps([]),
            "has_tool_call": False,
            "source": "glaive_neg_with_tools",
        })

    # Add some Glaive negatives (no tools) to fill up
    remaining = args.max_negatives - n_neg_tools
    if remaining > 0:
        random.shuffle(negative_no_tools)
        for idx in negative_no_tools[:remaining]:
            s = glaive[idx]
            query = parse_glaive_query(s["chat"])

            records.append({
                "query": query,
                "tools": json.dumps([]),
                "tool_names": json.dumps([]),
                "called_tools": json.dumps([]),
                "has_tool_call": False,
                "source": "glaive_neg_no_tools",
            })

    # Create dataset
    ds = Dataset.from_list(records)
    ds = ds.shuffle(seed=args.seed)
    ds.save_to_disk(str(output_path))

    # Stats
    n_pos = sum(1 for r in records if r["has_tool_call"])
    n_neg = sum(1 for r in records if not r["has_tool_call"])
    console.print(f"\n[green]Mixed dataset saved to {output_path}[/green]")
    console.print(f"  Total: {len(records)}")
    console.print(f"  Positive (tool call): {n_pos} ({n_pos/len(records)*100:.1f}%)")
    console.print(f"  Negative (no call):   {n_neg} ({n_neg/len(records)*100:.1f}%)")

    # Save metadata
    meta = {
        "total": len(records),
        "positive": n_pos,
        "negative": n_neg,
        "negative_with_tools": n_neg_tools,
        "negative_no_tools": n_neg - n_neg_tools,
        "sources": {"xlam": len(xlam), "glaive_neg": n_neg},
    }
    with open(output_path / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
