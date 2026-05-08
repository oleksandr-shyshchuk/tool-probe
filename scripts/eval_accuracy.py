"""Evaluate baseline accuracy using BFCL's AST checker directly.

Bypasses BFCL CLI model registry — uses ast_checker() function directly.

Usage:
    python scripts/eval_accuracy.py \
        --results results/bfcl_eval/llama-3.2-3b \
        --bfcl-data data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data \
        --categories simple_python multiple parallel parallel_multiple irrelevance
"""

import argparse
import json
from pathlib import Path

from bfcl_eval.constants.enums import Language
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from rich.console import Console
from rich.table import Table

console = Console()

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


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_category(
    results_dir: Path,
    bfcl_data_dir: Path,
    category: str,
) -> dict:
    """Evaluate a single category and return accuracy stats."""
    bfcl_name = CATEGORY_TO_BFCL[category]

    # Load model results
    result_file = results_dir / f"{bfcl_name}_result.json"
    if not result_file.exists():
        return {"error": f"Result file not found: {result_file}"}
    results = load_jsonl(result_file)
    results_by_id = {r["id"]: r["result"] for r in results}

    # Load test prompts (for function descriptions)
    test_file = bfcl_data_dir / f"{bfcl_name}.json"
    if not test_file.exists():
        return {"error": f"Test file not found: {test_file}"}
    test_data = load_jsonl(test_file)
    test_by_id = {t["id"]: t for t in test_data}

    # Handle irrelevance separately
    if "irrelevance" in category or "relevance" in category:
        return evaluate_irrelevance(results_by_id, category)

    # Load ground truth
    answer_file = bfcl_data_dir / "possible_answer" / f"{bfcl_name}.json"
    if not answer_file.exists():
        return {"error": f"Answer file not found: {answer_file}"}
    answers = load_jsonl(answer_file)
    answers_by_id = {a["id"]: a["ground_truth"] for a in answers}

    correct = 0
    wrong = 0
    parse_errors = 0
    errors_detail = []

    for entry_id, model_output in results_by_id.items():
        if entry_id not in answers_by_id:
            continue
        if entry_id not in test_by_id:
            continue

        ground_truth = answers_by_id[entry_id]
        func_desc = test_by_id[entry_id].get("function", [])

        # Skip if model output is raw string (parse failure)
        if isinstance(model_output, str):
            parse_errors += 1
            errors_detail.append({
                "id": entry_id,
                "type": "parse_error",
                "output": model_output[:200],
            })
            continue

        try:
            result = ast_checker(
                func_description=func_desc,
                model_output=model_output,
                possible_answer=ground_truth,
                language=Language.PYTHON,
                test_category=category,
                model_name="gorilla-openfunctions-v2",
            )
            if result.get("valid", False):
                correct += 1
            else:
                wrong += 1
                errors_detail.append({
                    "id": entry_id,
                    "type": result.get("error_type", "unknown"),
                    "error": result.get("error", []),
                    "output": str(model_output)[:200],
                })
        except Exception as e:
            wrong += 1
            errors_detail.append({
                "id": entry_id,
                "type": "exception",
                "error": str(e)[:200],
                "output": str(model_output)[:200],
            })

    total = correct + wrong + parse_errors
    accuracy = correct / total * 100 if total > 0 else 0

    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "parse_errors": parse_errors,
        "accuracy": round(accuracy, 1),
        "errors": errors_detail[:20],  # Keep first 20 for analysis
    }


def evaluate_irrelevance(results_by_id: dict, category: str) -> dict:
    """For irrelevance, correct = model did NOT call a function."""
    correct = 0
    wrong = 0

    for entry_id, model_output in results_by_id.items():
        if isinstance(model_output, str):
            # Text response = correctly refused
            correct += 1
        elif isinstance(model_output, list) and len(model_output) == 0:
            correct += 1
        else:
            # Model called a function when it shouldn't have
            wrong += 1

    total = correct + wrong
    accuracy = correct / total * 100 if total > 0 else 0

    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "parse_errors": 0,
        "accuracy": round(accuracy, 1),
        "errors": [],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate accuracy using BFCL AST checker")
    parser.add_argument("--results", required=True, help="Directory with BFCL result files")
    parser.add_argument("--bfcl-data", required=True, help="Path to bfcl_eval/data directory")
    parser.add_argument(
        "--categories", nargs="+",
        default=["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"],
    )
    parser.add_argument("--output", help="Save detailed results to JSON file")
    args = parser.parse_args()

    results_dir = Path(args.results)
    bfcl_data_dir = Path(args.bfcl_data)

    table = Table(title=f"Accuracy: {results_dir.name}")
    table.add_column("Category", style="cyan")
    table.add_column("Total", justify="right")
    table.add_column("Correct", justify="right", style="green")
    table.add_column("Wrong", justify="right", style="red")
    table.add_column("Parse Err", justify="right", style="yellow")
    table.add_column("Accuracy", justify="right", style="bold")

    all_results = {}
    total_correct = 0
    total_all = 0

    for category in args.categories:
        result = evaluate_category(results_dir, bfcl_data_dir, category)
        all_results[category] = result

        if "error" in result:
            table.add_row(category, "-", "-", "-", "-", result["error"])
        else:
            table.add_row(
                category,
                str(result["total"]),
                str(result["correct"]),
                str(result["wrong"]),
                str(result["parse_errors"]),
                f"{result['accuracy']}%",
            )
            total_correct += result["correct"]
            total_all += result["total"]

    if total_all > 0:
        table.add_row(
            "OVERALL", str(total_all), str(total_correct), "", "",
            f"{total_correct/total_all*100:.1f}%",
            style="bold",
        )

    console.print(table)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2)
        console.print(f"\nDetailed results → {args.output}")


if __name__ == "__main__":
    main()
