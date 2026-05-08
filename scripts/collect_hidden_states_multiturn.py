"""[Exploratory] Collect hidden states from BFCL multi-turn data.

This is an exploratory pipeline kept for reference; results land in
`results/exploratory/multiturn/` and are NOT included in the headline
numbers (see `results/exploratory/README.md`).

Caveat for `--mode last_turn`: prior assistant tool-call turns are
synthesised with `arguments: "{}"` and tool-result content
`'{"result": "ok"}'` (teacher-forced approximation), because real
arguments and results require BFCL's stateful sandbox which is not in
this pipeline. The probe therefore sees a synthetic conversational
shape, not a realistic multi-turn distribution. Treat as
prompt-shape robustness only.

Mirrors `scripts/collect_hidden_states.py` but consumes the BFCL v4
multi-turn categories (`multi_turn_base`, `multi_turn_miss_func`,
`multi_turn_miss_param`). Produces the same HDF5 schema so downstream
sweep / robustness scripts work unchanged.

Two extraction modes:
  --mode turn1     : use only the first user turn (directly comparable to
                     single-turn BFCL probe results).
  --mode last_turn : feed the full conversation up to the LAST user turn,
                     synthesising prior assistant tool-call turns from the
                     gold `path` field (teacher-forced approximation; see
                     NOTE in `format_history`). Hidden state is taken at
                     the last token of the final user message.

Usage:
    python scripts/collect_hidden_states_multiturn.py \
        --model-key llama-3.2-3b \
        --mode turn1 \
        --output data/hidden_states/llama-3.2-3b/bfcl_v4_multiturn_turn1.h5

    python scripts/collect_hidden_states_multiturn.py \
        --model-key qwen2.5-3b-native \
        --mode last_turn \
        --output data/hidden_states/qwen2.5-3b-native/bfcl_v4_multiturn_last_turn.h5

    # No-GPU dry run: print prompts + labels for the first 3 samples per
    # category and exit before instantiating any model.
    python scripts/collect_hidden_states_multiturn.py \
        --model-key llama-3.2-3b --mode turn1 --dry-run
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

# Multi-turn BFCL categories. We deliberately skip `multi_turn_long_context`
# (also tool-needed) so the label distribution roughly matches Phase 1's
# 67%/33% split: 200 base (label=1) + 200 miss_func (label=0) + 200
# miss_param (label=0).
CATEGORIES = [
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
]

# Explicit no-tool category set. miss_func / miss_param both expect the
# model to *not* emit a tool call (refusal or follow-up question). Mirrors
# the explicit-set idiom in `collect_hidden_states.py` so unknown
# categories fail loudly instead of being silently misbinarised.
NO_TOOL_CATEGORIES = frozenset({"multi_turn_miss_func", "multi_turn_miss_param"})

CATEGORY_TO_FILE = {c: f"BFCL_v4_{c}" for c in CATEGORIES}

# BFCL multi-turn class -> function-doc file (snake_case stem). Derived
# from `bfcl_eval/constants/executable_backend_config.py:CLASS_FILE_PATH_MAPPING`
# in the gorilla checkout.
CLASS_TO_DOC_STEM = {
    "GorillaFileSystem": "gorilla_file_system",
    "MathAPI": "math_api",
    "MessageAPI": "message_api",
    "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "VehicleControlAPI": "vehicle_control",
    "WebSearchAPI": "web_search",
    "MemoryAPI_kv": "memory_kv",
    "MemoryAPI_vector": "memory_vector",
    "MemoryAPI_rec_sum": "memory_rec_sum",
}


def _load_class_doc(doc_dir: Path, class_name: str) -> list[dict]:
    """Load function specs (one per line) for a multi-turn class."""
    if class_name not in CLASS_TO_DOC_STEM:
        raise ValueError(
            f"Unknown multi-turn class {class_name!r}. Update CLASS_TO_DOC_STEM."
        )
    path = doc_dir / f"{CLASS_TO_DOC_STEM[class_name]}.json"
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_multiturn_samples(bfcl_data_dir: Path) -> list[dict]:
    """Load multi-turn BFCL samples + their function specs."""
    func_doc_dir = bfcl_data_dir / "multi_turn_func_doc"
    samples: list[dict] = []

    for category in CATEGORIES:
        path = bfcl_data_dir / f"{CATEGORY_TO_FILE[category]}.json"
        if not path.exists():
            console.print(f"[yellow]Skipping {category}: {path} not found[/yellow]")
            continue

        with open(path) as f:
            entries = [json.loads(line) for line in f if line.strip()]

        for entry in entries:
            # `question` is a list of turn-message-lists. Each inner list is
            # the user message(s) for that turn. miss_func samples can have
            # an empty `[]` turn (the dropped/missed function turn) — we
            # filter those out so they don't break formatting.
            turns_raw = entry["question"]
            turns = [t for t in turns_raw if t]

            involved_classes = entry.get("involved_classes", [])
            functions: list[dict] = []
            seen_names: set[str] = set()
            excluded = set(entry.get("excluded_function", []))
            for cls in involved_classes:
                for fn in _load_class_doc(func_doc_dir, cls):
                    if fn["name"] in excluded or fn["name"] in seen_names:
                        continue
                    seen_names.add(fn["name"])
                    functions.append(fn)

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
                "turns": turns,                 # list[list[message]]
                "path": entry.get("path", []),  # list["Class.method"] gold
                "involved_classes": involved_classes,
                "functions": functions,
                "is_irrelevance": is_irrelevance,
                "label_irrelevance": 0 if is_irrelevance else 1,
                "tools_count": len(functions),
            })

    # Deterministic row order (mirrors collect_hidden_states.py).
    samples.sort(key=lambda s: s["id"])
    return samples


def _flatten_turn(turn_msgs: list[dict]) -> list[dict]:
    """A BFCL turn is a list of role messages; usually one user msg."""
    return list(turn_msgs)


def format_history(sample: dict, mode: str) -> list[dict]:
    """Build the chat-template message list for a sample.

    `turn1`: just the first user turn.
    `last_turn`: prior user turns + synthesised assistant tool-call turns
        derived from the gold `path` (Class.method strings) + a placeholder
        tool result, then the final user turn.

    NOTE (teacher-forced approximation): BFCL multi-turn `path` only stores
    method names (`Class.method`), not their arguments. Real argument
    recovery requires running BFCL's stateful sandbox in
    `bfcl_eval.eval_checker.multi_turn_eval` to replay each turn — out of
    scope for the first pass. We emit empty argument dicts (`{}`) and a
    canned `{"result": "ok"}` tool result. This is a conservative
    approximation: the conversation structure is real, the contents of
    prior assistant tool calls are placeholders. This caveat is loud-coded
    here and re-stated in the script docstring.
    """
    turns: list[list[dict]] = sample["turns"]
    if not turns:
        return []

    if mode == "turn1":
        return _flatten_turn(turns[0])

    if mode != "last_turn":
        raise ValueError(f"Unknown mode: {mode!r}")

    # last_turn: prior turns + synthetic assistant/tool history + final user turn.
    # We emit ONE assistant message per tool call (Llama's chat template
    # rejects multi-tool-call assistant turns). Calls are distributed
    # 1:1 onto the first prior user turn; if there are more calls than
    # prior turns we keep them all attached to turn 0 (still one
    # assistant message per call). This keeps each chat-template tool
    # call structurally valid across Llama / Qwen / Phi.
    path = sample["path"]
    msgs: list[dict] = []
    for turn_idx, turn in enumerate(turns[:-1]):
        msgs.extend(_flatten_turn(turn))
        if turn_idx == 0 and path:
            for i, fq_name in enumerate(path):
                # fq_name is "ClassName.method"; the function name we
                # injected into `tools` is just `method`.
                method = fq_name.split(".", 1)[-1]
                tc_id = f"call_{turn_idx}_{i}"
                msgs.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": method,
                                # NOTE: placeholder args — real args
                                # require BFCL's stateful sandbox.
                                # Documented in `format_history` docstring.
                                "arguments": "{}",
                            },
                        }
                    ],
                })
                msgs.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": method,
                    "content": '{"result": "ok"}',
                })
        else:
            # No path entries to distribute; emit a benign assistant ack so
            # the chat template doesn't see two consecutive user turns.
            msgs.append({"role": "assistant", "content": "Understood."})
    # Final user turn (extract hidden state at its last token):
    msgs.extend(_flatten_turn(turns[-1]))
    return msgs


def format_prompt_sysprompt(sample: dict, tokenizer, mode: str) -> str:
    """Format with tools described in system prompt."""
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

    history = format_history(sample, mode)

    # Merge consecutive same-role messages (Mistral template requires this;
    # also a no-op for Llama/Qwen/Phi when roles already alternate).
    raw_msgs = [{"role": "system", "content": system}] + history
    messages = [raw_msgs[0]]
    for msg in raw_msgs[1:]:
        if msg.get("role") == messages[-1].get("role") and "tool_calls" not in msg \
                and "tool_calls" not in messages[-1]:
            messages[-1]["content"] = (messages[-1].get("content") or "") + "\n" + (
                msg.get("content") or ""
            )
        else:
            messages.append(msg)
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def format_prompt_native(sample: dict, tokenizer, mode: str) -> str:
    """Format with tokenizer's native `tools=` parameter."""
    functions = sample["functions"]
    history = format_history(sample, mode)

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
            history, tools=tools, tokenize=False, add_generation_prompt=True,
        )
    messages = [{"role": "system", "content": "You are a helpful assistant."}] + history
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def _format_for(sample: dict, tokenizer, template: str, mode: str) -> str:
    if template == "native":
        return format_prompt_native(sample, tokenizer, mode)
    return format_prompt_sysprompt(sample, tokenizer, mode)


def run_dry_run(
    model_key: str,
    bfcl_data_dir: str,
    mode: str,
    n_per_category: int = 3,
):
    """Format prompts for the first N samples per category and print them.

    Loads the tokenizer (cheap) but never instantiates the model — safe to
    run on any machine with no GPU.
    """
    config = MODEL_CONFIGS[model_key]
    hf_id = config["hf_id"]
    template = config["template"]

    console.print(
        f"[bold]Dry run: {hf_id} | template={template} | mode={mode}[/bold]"
    )
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = load_multiturn_samples(Path(bfcl_data_dir))

    # First N per category, in original-but-now-sorted order.
    by_cat: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for s in samples:
        if len(by_cat[s["category"]]) < n_per_category:
            by_cat[s["category"]].append(s)

    for category, group in by_cat.items():
        console.print(f"\n[bold cyan]=== {category} ({len(group)} shown) ===[/bold cyan]")
        for s in group:
            prompt = _format_for(s, tokenizer, template, mode)
            tok_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            console.print(
                f"  id={s['id']} label={s['label_irrelevance']} "
                f"tools={s['tools_count']} prompt_chars={len(prompt)} "
                f"prompt_tokens={tok_len}"
            )
            preview = prompt[:200].replace("\n", " ")
            console.print(f"  preview: {preview!r}")


def collect(
    model_key: str,
    output_path: str,
    bfcl_data_dir: str,
    mode: str,
    max_length: int = 8192,
    load_in_8bit: bool = False,
    adapter_path: str | None = None,
    cpu_offload: bool = False,
    gpu_max_memory: str = "13GiB",
):
    config = MODEL_CONFIGS[model_key]
    hf_id = config["hf_id"]
    template = config["template"]

    console.print(
        f"[bold]Model: {hf_id} (template: {template}, mode: {mode})[/bold]"
    )

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Cut from the LEFT when prompts exceed max_length so the last token
    # remains the assistant generation prefix (probe's anchor point).
    # Right-side truncation (HF default) would leave the hidden state pinned
    # somewhere inside the system prompt's JSON tool spec — meaningless
    # for the probe task.
    tokenizer.truncation_side = "left"

    if load_in_8bit:
        from transformers import BitsAndBytesConfig
        load_kwargs = {
            "device_map": "cuda",
            "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
        }
        console.print("  [yellow]Loading in 8-bit quantization[/yellow]")
    elif cpu_offload:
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
    console.print(f"  VRAM: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    samples = load_multiturn_samples(Path(bfcl_data_dir))
    console.print(f"  Samples: {len(samples)}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(str(out_path), "w") as f:
        N = len(samples)

        ds_last = f.create_dataset(
            "hidden_last", shape=(N, num_layers, hidden_dim), dtype="float16",
        )
        ds_mean = f.create_dataset(
            "hidden_mean", shape=(N, num_layers, hidden_dim), dtype="float16",
        )
        ds_asst = f.create_dataset(
            "hidden_assistant", shape=(N, num_layers, hidden_dim), dtype="float16",
        )

        ids: list[str] = []
        categories: list[str] = []
        labels_irr: list[int] = []
        tools_counts: list[int] = []
        prompt_lens: list[int] = []

        try:
            input_device = next(model.get_input_embeddings().parameters()).device
        except Exception:
            input_device = torch.device("cuda")

        for idx, sample in enumerate(track(samples, description="Collecting...")):
            prompt = _format_for(sample, tokenizer, template, mode)
            # add_special_tokens=False — chat templates already emit the
            # model's BOS token (e.g. <|begin_of_text|> for Llama 3); the
            # tokenizer's default add_special_tokens=True would prepend a
            # second BOS, which corrupts the position of the probe anchor.
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True,
                max_length=max_length, add_special_tokens=False,
            ).to(input_device)

            seq_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                base = getattr(model, "model", model)
                outputs = base(**inputs, output_hidden_states=True)

            last_pos = seq_len - 1
            h_last_layers = []
            h_mean_layers = []
            for layer_hs in outputs.hidden_states[1:]:  # skip embedding
                h = layer_hs.squeeze(0)
                h_last_layers.append(h[last_pos].cpu().to(torch.float16))
                h_mean_layers.append(h.mean(dim=0).cpu().to(torch.float16))

            h_last = torch.stack(h_last_layers)
            h_mean = torch.stack(h_mean_layers)

            ds_last[idx] = h_last.numpy()
            ds_mean[idx] = h_mean.numpy()
            ds_asst[idx] = h_last.numpy()  # same as last for add_generation_prompt=True

            ids.append(sample["id"])
            categories.append(sample["category"])
            labels_irr.append(sample["label_irrelevance"])
            tools_counts.append(sample["tools_count"])
            prompt_lens.append(seq_len)

            del outputs, h_last_layers, h_mean_layers
            if idx % 100 == 0:
                torch.cuda.empty_cache()

        dt = h5py.string_dtype()
        f.create_dataset("sample_ids", data=np.array(ids, dtype=object), dtype=dt)
        f.create_dataset("categories", data=np.array(categories, dtype=object), dtype=dt)
        f.create_dataset("label_irrelevance", data=np.array(labels_irr, dtype=np.int8))
        f.create_dataset("tools_count", data=np.array(tools_counts, dtype=np.int16))
        f.create_dataset("prompt_len", data=np.array(prompt_lens, dtype=np.int32))

        f.attrs["model_key"] = model_key
        f.attrs["hf_id"] = hf_id
        f.attrs["template"] = template
        f.attrs["mode"] = mode
        f.attrs["num_layers"] = num_layers
        f.attrs["hidden_dim"] = hidden_dim
        f.attrs["num_samples"] = N

    console.print(f"\n[green]Saved {N} samples to {out_path}[/green]")
    console.print(f"  File size: {out_path.stat().st_size / 1e9:.2f} GB")


def main():
    parser = argparse.ArgumentParser(
        description="Collect hidden states for multi-turn BFCL probing",
    )
    parser.add_argument(
        "--model-key", required=True, choices=list(MODEL_CONFIGS.keys()),
        help="Model configuration key",
    )
    parser.add_argument(
        "--mode", required=True, choices=["turn1", "last_turn"],
        help="turn1: first user turn only. "
             "last_turn: full conversation with synthesised prior tool calls.",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output HDF5 path. Defaults to "
             "data/hidden_states/{model_key}/bfcl_v4_multiturn_{mode}.h5",
    )
    parser.add_argument(
        "--bfcl-data",
        default="data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
        help="Path to BFCL data directory",
    )
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument(
        "--load-in-8bit", action="store_true",
        help="Load model in 8-bit quantization (saves VRAM)",
    )
    parser.add_argument(
        "--cpu-offload", action="store_true",
        help="bf16 with accelerate device_map=auto + CPU offload "
             "(use for 7B on 16 GB VRAM; bit-identical to fully-on-GPU bf16)",
    )
    parser.add_argument(
        "--gpu-max-memory", default="13GiB",
        help="VRAM budget for the GPU shard when --cpu-offload is set",
    )
    parser.add_argument(
        "--adapter", default=None,
        help="Path to LoRA adapter (merged before extraction)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Format the first 3 prompts per category and exit without "
             "loading the model (no GPU required)",
    )
    args = parser.parse_args()

    output = args.output or (
        f"data/hidden_states/{args.model_key}/bfcl_v4_multiturn_{args.mode}.h5"
    )

    if args.dry_run:
        run_dry_run(
            model_key=args.model_key,
            bfcl_data_dir=args.bfcl_data,
            mode=args.mode,
        )
        return

    collect(
        model_key=args.model_key,
        output_path=output,
        bfcl_data_dir=args.bfcl_data,
        mode=args.mode,
        max_length=args.max_length,
        load_in_8bit=args.load_in_8bit,
        adapter_path=args.adapter,
        cpu_offload=args.cpu_offload,
        gpu_max_memory=args.gpu_max_memory,
    )


if __name__ == "__main__":
    main()
