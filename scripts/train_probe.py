"""Train a probe on extracted hidden states.

Usage:
    # Quick test on 100-sample extraction
    python scripts/train_probe.py \
        --cache-dir data/cache/hidden_states/llama-3.2-3b \
        --layer 27 \
        --probe-type linear \
        --task relevance

    # Layer sweep
    python scripts/train_probe.py \
        --cache-dir data/cache/hidden_states/llama-3.2-3b \
        --layer 0 7 14 21 27 \
        --probe-type linear mlp \
        --task relevance tool_selection
"""

import argparse
import json
from pathlib import Path

import torch
from rich.console import Console
from rich.table import Table

from src.data.probe_dataset import load_probe_data
from src.models.probes import build_probe
from src.training.trainer import TrainConfig, train_probe

console = Console()


def run_experiment(
    cache_dir: str,
    layers: list[int],
    probe_types: list[str],
    tasks: list[str],
    config: TrainConfig,
    output_dir: str | None,
    device: str,
    use_wandb: bool,
):
    results = []
    wandb_run = None

    if use_wandb:
        import wandb
        wandb_run = wandb.init(project="tool-probe", tags=["probe-training"])

    for task in tasks:
        table = Table(title=f"Task: {task}")
        table.add_column("Layer", style="cyan")
        table.add_column("Probe", style="magenta")
        table.add_column("Accuracy", justify="right")
        table.add_column("F1", justify="right")
        table.add_column("Precision", justify="right")
        table.add_column("Recall", justify="right")
        table.add_column("Epoch", justify="right")
        table.add_column("Time", justify="right")

        for layer in layers:
            dataset, encoder = load_probe_data(cache_dir, layer, task)
            num_labels = 1 if task == "relevance" else encoder.num_labels
            input_dim = dataset.hidden_states.shape[1]

            console.print(
                f"\n[bold]Layer {layer}[/bold] | "
                f"samples={len(dataset)} | input_dim={input_dim} | num_labels={num_labels}"
            )

            for probe_type in probe_types:
                model = build_probe(probe_type, input_dim, num_labels)
                result = train_probe(model, dataset, config, task, device, wandb_run)

                m = result.test_metrics
                # Pick the right metric keys based on task
                if task == "relevance":
                    acc = m["accuracy"]
                    f1 = m["f1"]
                    prec = m["precision"]
                    rec = m["recall"]
                else:
                    acc = m["accuracy_sample"]
                    f1 = m["f1_micro"]
                    prec = m["precision_micro"]
                    rec = m["recall_micro"]

                table.add_row(
                    str(layer), probe_type,
                    f"{acc:.1%}", f"{f1:.1%}", f"{prec:.1%}", f"{rec:.1%}",
                    str(m["best_epoch"]), f"{m['train_time_s']:.1f}s",
                )

                results.append({
                    "layer": layer,
                    "probe_type": probe_type,
                    "task": task,
                    "metrics": m,
                })

        console.print(table)

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with open(out_path / "probe_results.json", "w") as f:
            json.dump(results, f, indent=2)
        console.print(f"\n[green]Results saved → {out_path / 'probe_results.json'}[/green]")

    if wandb_run:
        wandb_run.finish()


def main():
    parser = argparse.ArgumentParser(description="Train probes on hidden states")
    parser.add_argument("--cache-dir", required=True, help="Directory with hidden states + labels")
    parser.add_argument(
        "--layer", nargs="+", type=int, required=True, help="Layer indices to probe"
    )
    parser.add_argument(
        "--probe-type", nargs="+", default=["linear"],
        choices=["linear", "mlp", "attention"],
    )
    parser.add_argument(
        "--task", nargs="+", default=["relevance"],
        choices=["relevance", "tool_selection"],
    )
    parser.add_argument("--output", help="Output directory for results")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wandb", action="store_true", help="Log to W&B")
    args = parser.parse_args()

    config = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    run_experiment(
        cache_dir=args.cache_dir,
        layers=args.layer,
        probe_types=args.probe_type,
        tasks=args.task,
        config=config,
        output_dir=args.output,
        device=args.device,
        use_wandb=args.wandb,
    )


if __name__ == "__main__":
    main()
