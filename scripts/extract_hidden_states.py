"""Extract hidden states from a model for tool-calling probing.

Runs the model on formatted tool-calling prompts and saves
hidden states from specified layers for later probe training.

Usage:
    python scripts/extract_hidden_states.py \
        --model meta-llama/Llama-3.2-3B-Instruct \
        --dataset data/raw/xlam \
        --layers -1 -8 -16 -24 \
        --output data/cache/hidden_states \
        --max-samples 1000
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from rich.console import Console
from rich.progress import track
from transformers import AutoModelForCausalLM, AutoTokenizer

console = Console()


def format_tool_prompt(sample: dict, tokenizer) -> str:
    """Format a sample into a chat-style tool-calling prompt."""
    tools = json.loads(sample["tools"]) if isinstance(sample["tools"], str) else sample["tools"]
    query = sample["query"]

    if tools:
        system_content = (
            "You are a helpful assistant with access to the following tools. "
            "Use them when appropriate to answer the user's question.\n\n"
            f"Available tools:\n{json.dumps(tools, indent=2)}"
        )
    else:
        system_content = "You are a helpful assistant."

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": query},
    ]

    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract(
    model_name: str,
    dataset_path: str,
    layers: list[int],
    output_dir: str,
    max_samples: int | None,
    batch_size: int,
    max_length: int,
):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold]Loading model: {model_name}[/bold]")
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.config.output_hidden_states = True
    model.eval()

    num_layers = model.config.num_hidden_layers
    resolved_layers = [lyr if lyr >= 0 else num_layers + lyr for lyr in layers]
    console.print(f"Extracting layers: {layers} → resolved indices: {resolved_layers}")
    console.print(f"Model has {num_layers} layers total")

    console.print(f"[bold]Loading dataset: {dataset_path}[/bold]")
    ds = load_from_disk(dataset_path)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    console.print(f"Samples: {len(ds)}")

    all_hidden = {lyr: [] for lyr in resolved_layers}
    all_hidden_mean = {lyr: [] for lyr in resolved_layers}
    all_labels = []
    all_meta = []

    for i in track(range(0, len(ds), batch_size), description="Extracting..."):
        batch = ds[i : i + batch_size]
        prompts = []
        for j in range(len(batch["query"])):
            sample = {k: batch[k][j] for k in batch}
            prompts.append(format_tool_prompt(sample, tokenizer))

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to("cuda")

        with torch.no_grad():
            outputs = model(**inputs)

        # Pooling: extract both last-token and mean-pooled hidden states
        attention_mask = inputs["attention_mask"]
        seq_lengths = attention_mask.sum(dim=1) - 1  # last real token index

        for layer_idx in resolved_layers:
            hidden = outputs.hidden_states[layer_idx + 1]  # +1 because index 0 is embeddings

            # Last-token pooling
            last_hidden = hidden[torch.arange(hidden.size(0)), seq_lengths]
            all_hidden[layer_idx].append(last_hidden.cpu().float().numpy())

            # Mean pooling (masked)
            mask = attention_mask.unsqueeze(-1).float()  # (batch, seq, 1)
            mean_hidden = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            all_hidden_mean[layer_idx].append(mean_hidden.cpu().float().numpy())

        # Extract labels
        for j in range(len(batch["query"])):
            # Support both xLAM format (answers field) and mixed format (called_tools field)
            if "called_tools" in batch:
                # Mixed dataset format
                called_str = batch["called_tools"][j]
                called = json.loads(called_str) if isinstance(called_str, str) else called_str
                tools_str = batch["tool_names"][j]
                tool_names = json.loads(tools_str) if isinstance(tools_str, str) else tools_str
            else:
                # xLAM format
                answers = batch["answers"][j]
                if isinstance(answers, str):
                    answers = json.loads(answers)
                tools_str = batch["tools"][j]
                if isinstance(tools_str, str):
                    tools_list = json.loads(tools_str)
                else:
                    tools_list = tools_str
                tool_names = [
                    t.get("name", t.get("function", {}).get("name", "")) for t in tools_list
                ]
                called = [a.get("name", "") for a in answers] if isinstance(answers, list) else []

            all_labels.append({"tool_names": tool_names, "called_tools": called})
            all_meta.append({"query": batch["query"][j], "index": i + j})

        # Free GPU memory
        del outputs, inputs
        torch.cuda.empty_cache()

    # Save
    for layer_idx in resolved_layers:
        arr = np.concatenate(all_hidden[layer_idx], axis=0)
        np.save(output_path / f"hidden_layer_{layer_idx}.npy", arr)

        arr_mean = np.concatenate(all_hidden_mean[layer_idx], axis=0)
        np.save(output_path / f"hidden_layer_{layer_idx}_mean.npy", arr_mean)

        console.print(f"Saved layer {layer_idx}: last={arr.shape}, mean={arr_mean.shape}")

    with open(output_path / "labels.json", "w") as f:
        json.dump(all_labels, f)
    with open(output_path / "meta.json", "w") as f:
        json.dump(all_meta, f)

    console.print(f"\n[green]Done! Saved to {output_path}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Extract hidden states for probing")
    parser.add_argument("--model", required=True, help="HF model name or local path")
    parser.add_argument("--dataset", required=True, help="Path to dataset on disk")
    parser.add_argument(
        "--layers", nargs="+", type=int, default=[-1, -8, -16, -24],
        help="Layer indices to extract (negative = from end)",
    )
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for inference")
    parser.add_argument("--max-length", type=int, default=2048, help="Max sequence length")
    args = parser.parse_args()

    extract(
        model_name=args.model,
        dataset_path=args.dataset,
        layers=args.layers,
        output_dir=args.output,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
