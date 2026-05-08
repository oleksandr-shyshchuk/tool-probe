"""Collect hidden states from BFCL test data for probing experiments.

Extracts hidden states from all layers for each BFCL sample,
with three pooling strategies (last-token, mean, assistant-header).
Saves to HDF5 for efficient streaming during probe training.

Usage:
    python scripts/collect_hidden_states.py \
        --model-key llama-3.2-3b \
        --output data/hidden_states/llama-3.2-3b/bfcl_v4.h5

    python scripts/collect_hidden_states.py \
        --model-key qwen2.5-3b-native \
        --output data/hidden_states/qwen2.5-3b-native/bfcl_v4.h5
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from rich.console import Console
from rich.progress import track
from transformers import AutoModelForCausalLM, AutoTokenizer

console = Console()

MODEL_CONFIGS = {
    "llama-3.2-3b": {
        "hf_id": "meta-llama/Llama-3.2-3B-Instruct",
        "template": "sysprompt",
    },
    "qwen2.5-3b-native": {
        "hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "template": "native",
    },
    "qwen2.5-3b-sysprompt": {
        "hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "template": "sysprompt",
    },
    "phi-3.5-mini": {
        "hf_id": "microsoft/Phi-3.5-mini-instruct",
        "template": "sysprompt",
    },
    "qwen2.5-1.5b-native": {
        "hf_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "template": "native",
    },
    "qwen2.5-7b-native": {
        "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "template": "native",
    },
    "qwen2.5-7b-sysprompt": {
        "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "template": "sysprompt",
    },
    "mistral-7b": {
        "hf_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "template": "sysprompt",
    },
}

# BFCL categories to collect
CATEGORIES = [
    "simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance",
]

# Explicit no-tool category set. Replaces the prior `"relevance" in category`
# substring match — that idiom was correct for the 10 categories above but
# silently mislabelled `live_relevance` (BFCL has 16 such samples in the
# baseline split) as no_tool. Using an explicit set fails loudly on any
# unknown category instead of silent mis-binarisation.
NO_TOOL_CATEGORIES = frozenset({"irrelevance", "live_irrelevance"})

CATEGORY_TO_FILE = {c: f"BFCL_v4_{c}" for c in CATEGORIES}


def load_bfcl_samples(bfcl_data_dir: Path) -> list[dict]:
    """Load all BFCL samples with category labels."""
    samples = []
    for category in CATEGORIES:
        file_stem = CATEGORY_TO_FILE[category]
        path = bfcl_data_dir / f"{file_stem}.json"
        if not path.exists():
            console.print(f"[yellow]Skipping {category}: {path} not found[/yellow]")
            continue

        with open(path) as f:
            entries = [json.loads(line) for line in f if line.strip()]

        for entry in entries:
            # Extract question (unwrap nested list)
            q = entry["question"]
            if isinstance(q, list) and q and isinstance(q[0], list):
                question_msgs = q[0]
            elif isinstance(q, list) and q and isinstance(q[0], dict):
                question_msgs = q
            else:
                question_msgs = [{"role": "user", "content": str(q)}]

            if category in NO_TOOL_CATEGORIES:
                is_irrelevance = True
            elif category in CATEGORIES:
                is_irrelevance = False
            else:
                raise ValueError(
                    f"Unknown BFCL category {category!r}. Add it to "
                    "CATEGORIES and (if no-tool) NO_TOOL_CATEGORIES."
                )

            samples.append({
                "id": entry["id"],
                "category": category,
                "question_msgs": question_msgs,
                "functions": entry.get("function", []),
                "is_irrelevance": is_irrelevance,
                "label_irrelevance": 0 if is_irrelevance else 1,  # 0=no tool, 1=tool needed
                "tools_count": len(entry.get("function", [])),
            })

    # Sort by sample id so the row order in the H5 is deterministic and
    # independent of filesystem iteration order. Splits saved by sample-id
    # then map identically across re-extractions on different machines.
    samples.sort(key=lambda s: s["id"])
    return samples


def format_prompt_sysprompt(sample: dict, tokenizer) -> str:
    """Format with tools in system prompt."""
    functions = sample["functions"]
    if functions:
        system = (
            "You are a helpful assistant with access to the following functions. "
            "Call a function by responding with a JSON object: "
            '{"name": "function_name", "arguments": {...}}. '
            "If no function is relevant, respond normally.\n\n"
            f"Available functions:\n{json.dumps(functions, indent=2)}"
        )
    else:
        system = "You are a helpful assistant."

    # Merge consecutive same-role messages (required by Mistral template)
    raw_msgs = [{"role": "system", "content": system}] + sample["question_msgs"]
    messages = [raw_msgs[0]]
    for msg in raw_msgs[1:]:
        if msg["role"] == messages[-1]["role"]:
            messages[-1]["content"] += "\n" + msg["content"]
        else:
            messages.append(msg)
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
        messages = (
            [{"role": "system", "content": "You are a helpful assistant."}]
            + sample["question_msgs"]
        )
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )


def collect(
    model_key: str,
    output_path: str,
    bfcl_data_dir: str,
    max_length: int = 2048,
    load_in_8bit: bool = False,
    adapter_path: str | None = None,
    cpu_offload: bool = False,
    gpu_max_memory: str = "13GiB",
):
    config = MODEL_CONFIGS[model_key]
    hf_id = config["hf_id"]
    template = config["template"]

    console.print(f"[bold]Model: {hf_id} (template: {template})[/bold]")

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Cut from the LEFT when prompts exceed max_length so the last token
    # remains the assistant generation prefix (the probe's anchor point).
    # Right-side truncation (HF default) leaves the last-position hidden
    # state pinned somewhere inside the system-prompt JSON tool spec —
    # meaningless for the probe task. For Phi-3.5 this affected ~7.5% of
    # single-turn samples at max_length=2048 cap.
    tokenizer.truncation_side = "left"

    if load_in_8bit:
        from transformers import BitsAndBytesConfig
        load_kwargs = {
            "device_map": "cuda",
            "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
        }
        console.print("  [yellow]Loading in 8-bit quantization[/yellow]")
    elif cpu_offload:
        # bf16 with accelerate auto-placement: most layers on GPU, overflow on CPU.
        # Forward math is identical to a fully-on-GPU bf16 run (no quantization).
        load_kwargs = {
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "max_memory": {0: gpu_max_memory, "cpu": "60GiB"},
        }
        console.print(
            f"  [cyan]Loading in bf16 with CPU offload "
            f"(gpu_max={gpu_max_memory})[/cyan]"
        )
    else:
        load_kwargs = {"device_map": "cuda", "dtype": torch.bfloat16}

    model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)

    if adapter_path:
        from peft import PeftModel
        console.print(f"  [cyan]Loading LoRA adapter: {adapter_path}[/cyan]")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()

    num_layers = model.config.num_hidden_layers
    hidden_dim = model.config.hidden_size
    console.print(f"  Layers: {num_layers}, Hidden dim: {hidden_dim}")
    console.print(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    # Load BFCL samples
    samples = load_bfcl_samples(Path(bfcl_data_dir))
    console.print(f"  Samples: {len(samples)}")

    format_fn = format_prompt_native if template == "native" else format_prompt_sysprompt

    # Prepare output
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(str(out_path), "w") as f:
        N = len(samples)

        # Pre-allocate datasets (bf16 stored as float16)
        ds_last = f.create_dataset(
            "hidden_last", shape=(N, num_layers, hidden_dim), dtype="float16",
        )
        ds_mean = f.create_dataset(
            "hidden_mean", shape=(N, num_layers, hidden_dim), dtype="float16",
        )
        ds_asst = f.create_dataset(
            "hidden_assistant", shape=(N, num_layers, hidden_dim), dtype="float16",
        )

        # Metadata arrays
        ids = []
        categories = []
        labels_irr = []
        tools_counts = []
        prompt_lens = []

        # Target device for inputs: when accelerate dispatches across GPU/CPU,
        # `model.device` may report the embedding's device. Use the embedding
        # layer's device explicitly so input ids land where the first layer expects.
        try:
            input_device = next(model.get_input_embeddings().parameters()).device
        except Exception:
            input_device = torch.device("cuda")

        for idx, sample in enumerate(track(samples, description="Collecting...")):
            prompt = format_fn(sample, tokenizer)
            # add_special_tokens=False — chat templates already emit the
            # model's BOS token; the tokenizer's default would prepend a
            # second one and shift the probe anchor position.
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True,
                max_length=max_length, add_special_tokens=False,
            ).to(input_device)

            seq_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                # Use base model (skip lm_head) to save VRAM on large models
                base = getattr(model, "model", model)
                outputs = base(**inputs, output_hidden_states=True)

            # Extract per-layer pooled values without stacking all on GPU
            # hidden_states is tuple of (num_layers+1) tensors, each [1, seq, D]
            last_pos = seq_len - 1
            h_last_layers = []
            h_mean_layers = []
            for layer_hs in outputs.hidden_states[1:]:  # skip embedding
                h = layer_hs.squeeze(0)  # [seq, D]
                h_last_layers.append(h[last_pos].cpu().to(torch.float16))
                h_mean_layers.append(h.mean(dim=0).cpu().to(torch.float16))

            h_last = torch.stack(h_last_layers)  # [L, D] on CPU
            h_mean = torch.stack(h_mean_layers)  # [L, D] on CPU

            # Store as float16
            ds_last[idx] = h_last.numpy()
            ds_mean[idx] = h_mean.numpy()
            ds_asst[idx] = h_last.numpy()  # same as last for add_generation_prompt=True

            ids.append(sample["id"])
            categories.append(sample["category"])
            labels_irr.append(sample["label_irrelevance"])
            tools_counts.append(sample["tools_count"])
            prompt_lens.append(seq_len)

            # Free memory periodically
            del outputs, h_last_layers, h_mean_layers
            if idx % 100 == 0:
                torch.cuda.empty_cache()

        # Save metadata
        dt = h5py.string_dtype()
        f.create_dataset("sample_ids", data=np.array(ids, dtype=object), dtype=dt)
        f.create_dataset("categories", data=np.array(categories, dtype=object), dtype=dt)
        f.create_dataset("label_irrelevance", data=np.array(labels_irr, dtype=np.int8))
        f.create_dataset("tools_count", data=np.array(tools_counts, dtype=np.int16))
        f.create_dataset("prompt_len", data=np.array(prompt_lens, dtype=np.int32))

        # Store model info as attributes
        f.attrs["model_key"] = model_key
        f.attrs["hf_id"] = hf_id
        f.attrs["template"] = template
        f.attrs["num_layers"] = num_layers
        f.attrs["hidden_dim"] = hidden_dim
        f.attrs["num_samples"] = N

    console.print(f"\n[green]Saved {N} samples to {out_path}[/green]")
    console.print(f"  File size: {out_path.stat().st_size / 1e9:.2f} GB")


def main():
    parser = argparse.ArgumentParser(description="Collect hidden states for probing")
    parser.add_argument(
        "--model-key", required=True, choices=list(MODEL_CONFIGS.keys()),
        help="Model configuration key",
    )
    parser.add_argument("--output", required=True, help="Output HDF5 file path")
    parser.add_argument(
        "--bfcl-data",
        default="data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
        help="Path to BFCL data directory",
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--load-in-8bit", action="store_true",
                        help="Load model in 8-bit quantization (saves VRAM)")
    parser.add_argument("--cpu-offload", action="store_true",
                        help="bf16 with accelerate device_map=auto + CPU offload "
                             "(use for 7B on 16 GB VRAM; bit-identical to fully-on-GPU bf16)")
    parser.add_argument("--gpu-max-memory", default="13GiB",
                        help="VRAM budget for the GPU shard when --cpu-offload is set")
    parser.add_argument("--adapter", default=None,
                        help="Path to LoRA adapter (merged before extraction)")
    args = parser.parse_args()

    collect(
        model_key=args.model_key,
        output_path=args.output,
        bfcl_data_dir=args.bfcl_data,
        max_length=args.max_length,
        load_in_8bit=args.load_in_8bit,
        adapter_path=args.adapter,
        cpu_offload=args.cpu_offload,
        gpu_max_memory=args.gpu_max_memory,
    )


if __name__ == "__main__":
    main()
