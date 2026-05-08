"""Convert our baseline responses to BFCL-compatible result format.

BFCL expects JSONL with:
    {"id": "simple_python_0", "result": [{"function_name": {"param1": val1}}]}

Our format:
    {"id": "simple_python_0", "response": "raw text from model", ...}

This script parses the raw text responses into structured function calls.
"""

import argparse
import json
import re
from pathlib import Path

from rich.console import Console

console = Console()

# Map our category names to BFCL file naming
CATEGORY_TO_BFCL = {
    "simple_python": "BFCL_v4_simple_python",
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


def parse_function_calls(response_text: str) -> list[dict]:
    """Parse raw model response text into list of function call dicts.

    Expected output format: [{"function_name": {"param1": val1, ...}}, ...]
    """
    text = response_text.strip()

    # Extract from <tool_call> XML tags (Qwen native format)
    tool_call_pattern = r'<tool_call>\s*(\{.*?\})\s*</tool_call>'
    tool_call_matches = re.findall(tool_call_pattern, text, re.DOTALL)
    if tool_call_matches:
        calls = []
        for match in tool_call_matches:
            try:
                obj = json.loads(match)
                if "name" in obj and "arguments" in obj:
                    args = obj["arguments"]
                    if isinstance(args, str):
                        args = json.loads(args)
                    calls.append({obj["name"]: args})
            except json.JSONDecodeError:
                continue
        if calls:
            return calls

    # Fallback: find JSON objects in raw text
    calls = []
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(json_pattern, text)

    for match in matches:
        try:
            obj = json.loads(match)
        except json.JSONDecodeError:
            # Try fixing common issues: double braces
            cleaned = match.replace("{{", "{").replace("}}", "}")
            try:
                obj = json.loads(cleaned)
            except json.JSONDecodeError:
                continue

        # Convert {"name": "func", "arguments": {...}} → {"func": {...}}
        if "name" in obj and "arguments" in obj:
            func_name = obj["name"]
            args = obj["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({func_name: args})
        elif "name" in obj and "parameters" in obj:
            calls.append({obj["name"]: obj["parameters"]})
        elif len(obj) == 1:
            # Already in {func_name: {args}} format
            key = list(obj.keys())[0]
            if isinstance(obj[key], dict):
                calls.append(obj)

    return calls


def is_irrelevance_response(response_text: str) -> bool:
    """Check if the model correctly refused to call a function."""
    text = response_text.lower()
    refusal_indicators = [
        "no function",
        "none of the",
        "not relevant",
        "doesn't match",
        "does not match",
        "cannot be",
        "no suitable",
        "not applicable",
        "don't have a function",
        "no appropriate",
        "not available",
        "irrelevant",
    ]
    return any(ind in text for ind in refusal_indicators)


def convert(input_dir: str, output_dir: str, model_name: str):
    input_path = Path(input_dir)
    output_path = Path(output_dir) / model_name
    output_path.mkdir(parents=True, exist_ok=True)

    stats = {}

    for responses_file in sorted(input_path.glob("*_responses.json")):
        # Extract category name from filename
        category = responses_file.stem.replace("_responses", "")
        bfcl_name = CATEGORY_TO_BFCL.get(category)
        if not bfcl_name:
            console.print(f"[yellow]Skipping unknown category: {category}[/yellow]")
            continue

        with open(responses_file) as f:
            responses = json.load(f)

        console.print(f"\n[bold]{category}[/bold] ({len(responses)} samples)")

        is_irrelevance = category in {"irrelevance", "live_irrelevance"}
        results = []
        parse_success = 0
        parse_fail = 0

        for resp in responses:
            entry_id = resp["id"]
            raw_text = resp["response"]

            if is_irrelevance:
                # For irrelevance, a correct response is NOT calling any function
                if is_irrelevance_response(raw_text):
                    results.append({"id": entry_id, "result": "No function call is needed."})
                else:
                    # Model incorrectly tried to call a function
                    calls = parse_function_calls(raw_text)
                    results.append({"id": entry_id, "result": calls if calls else raw_text})
            else:
                calls = parse_function_calls(raw_text)
                if calls:
                    results.append({"id": entry_id, "result": calls})
                    parse_success += 1
                else:
                    # Failed to parse — store raw text
                    results.append({"id": entry_id, "result": raw_text})
                    parse_fail += 1

        # Write BFCL-compatible JSONL
        out_file = output_path / f"{bfcl_name}_result.json"
        with open(out_file, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")

        if not is_irrelevance:
            console.print(f"  Parsed: {parse_success}/{len(responses)}, Failed: {parse_fail}")
        console.print(f"  → {out_file}")

        stats[category] = {
            "total": len(responses),
            "parsed": parse_success if not is_irrelevance else "N/A",
        }

    console.print(f"\n[green]Done! Results in {output_path}[/green]")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Convert responses to BFCL format")
    parser.add_argument("--input", required=True, help="Directory with *_responses.json files")
    parser.add_argument("--output", required=True, help="BFCL result directory")
    parser.add_argument("--model-name", required=True, help="Model name for BFCL")
    args = parser.parse_args()

    convert(args.input, args.output, args.model_name)


if __name__ == "__main__":
    main()
