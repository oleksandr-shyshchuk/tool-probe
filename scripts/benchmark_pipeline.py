"""End-to-end pipeline latency benchmark: probe vs generation, fairly compared.

Measures the full pipeline cost on the *same prompts*, using identical warmup
and synchronisation guards, and writes:

  - <output>/full_pipeline_latency.json  (canonical 83-tok prompt)
  - <output>/latency_by_seqlen.json       (short / medium / long prompts)

Probe pipeline:    tokenize → forward to probe layer → hidden_last → linear
Generation pipeline: tokenize → generate(max_new_tokens) → decode

Both timers are bracketed by `torch.cuda.synchronize()` and warm up for
several iterations before measurement, so the comparison is apples-to-apples.

Usage:
    python scripts/benchmark_pipeline.py \\
        --model meta-llama/Llama-3.2-3B-Instruct \\
        --h5 data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \\
        --layer 26 \\
        --output results/phase2/benchmark/pipeline \\
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.table import Table
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.splits import stratified_split
from src.training.determinism import set_deterministic_seed

console = Console()


# ─── Probe training (same recipe as Phase 1 sweep_layers / robustness) ─────


def train_linear_probe(X_train, y_train, X_val, y_val, dim, device, seed=42):
    torch.manual_seed(seed)
    model = nn.Linear(dim, 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    pw = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    Xt = torch.from_numpy(X_train).float()
    yt = torch.from_numpy(y_train).float().unsqueeze(1)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=64, shuffle=True)
    Xv = torch.from_numpy(X_val).float().to(device)

    best_f1, best_state, wait = -1.0, None, 0
    for _ in range(50):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = crit(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            preds = (torch.sigmoid(model(Xv)) > 0.5).cpu().numpy().ravel()
        f1 = f1_score(y_val, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


# ─── Pipeline timers ────────────────────────────────────────────────────────


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_probe_pipeline(tokenizer, model, probe, prompt, layer, device,
                         n_runs=100, warmup=10):
    """Tokenize → forward to layer → hidden_last → linear → decision."""
    base = getattr(model, "model", model)

    def one_run():
        _sync(device)
        t0 = time.perf_counter()
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=2048, add_special_tokens=False).to(device)
        with torch.no_grad():
            outputs = base(**inputs, output_hidden_states=True)
            # +1 because hidden_states[0] = raw embeddings (skipped during
            # collection). Probe layer L matches collect_hidden_states.py.
            h = outputs.hidden_states[layer + 1][:, -1, :].float()
            _ = torch.sigmoid(probe(h))
        _sync(device)
        return time.perf_counter() - t0

    for _ in range(warmup):
        one_run()
    lats = np.array([one_run() for _ in range(n_runs)]) * 1000  # ms

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048,
                       add_special_tokens=False)
    return _stats(lats, prompt_tokens=int(inputs["input_ids"].shape[1]),
                  n_runs=n_runs, warmup=warmup)


def time_generation_pipeline(tokenizer, model, prompt, max_new_tokens, device,
                              n_runs=50, warmup=5):
    """Tokenize → generate(max_new_tokens) → decode."""

    def one_run():
        _sync(device)
        t0 = time.perf_counter()
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                           max_length=2048, add_special_tokens=False).to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        _ = tokenizer.decode(new_tokens, skip_special_tokens=True)
        _sync(device)
        return time.perf_counter() - t0

    for _ in range(warmup):
        one_run()
    lats = np.array([one_run() for _ in range(n_runs)]) * 1000

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048,
                       add_special_tokens=False)
    return _stats(lats, prompt_tokens=int(inputs["input_ids"].shape[1]),
                  generate_max_tokens=max_new_tokens, n_runs=n_runs, warmup=warmup)


def _stats(lats: np.ndarray, **extra) -> dict:
    return {
        "mean": round(float(lats.mean()), 2),
        "median": round(float(np.median(lats)), 2),
        "std": round(float(lats.std()), 2),
        "p95": round(float(np.percentile(lats, 95)), 2),
        "p99": round(float(np.percentile(lats, 99)), 2),
        "min": round(float(lats.min()), 2),
        "max": round(float(lats.max()), 2),
        **extra,
    }


# ─── Prompt construction (mimic collect_hidden_states.format_prompt_sysprompt
#     for Llama, format_prompt_native for Qwen — same template the probe sees)


def build_prompt(tokenizer, template: str, query: str,
                 functions: list | None = None) -> str:
    if template == "native" and functions:
        tools = [{"type": "function", "function": fn} for fn in functions]
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": query}],
            tools=tools, tokenize=False, add_generation_prompt=True,
        )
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
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system},
         {"role": "user", "content": query}],
        tokenize=False, add_generation_prompt=True,
    )


# A small fixed-length set for §13.9 latency-by-seq-len so the run is
# self-contained and reproducible without depending on BFCL JSON ordering.
_FN_GET_WEATHER = {
    "name": "get_weather",
    "description": "Get current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name"},
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city"],
    },
}


def short_prompt_inputs():
    return ("What's the weather in Kyiv?", [_FN_GET_WEATHER])


def medium_prompt_inputs():
    fns = [_FN_GET_WEATHER, {
        "name": "send_email",
        "description": "Send an email to a recipient.",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
    }]
    q = ("I'm planning a trip to Tokyo next week. Can you check the forecast and "
         "let me know if I should pack an umbrella? If it'll rain, also send a note "
         "to my travel buddy alex@example.com.")
    return (q, fns)


def long_prompt_inputs():
    # Pad with extra tool schemas to reach ~600 tokens
    fns = [_FN_GET_WEATHER]
    for i in range(8):
        fns.append({
            "name": f"helper_fn_{i}",
            "description": (
                f"Helper function {i} that performs some action with several parameters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "arg_a": {"type": "string", "description": "First argument"},
                    "arg_b": {"type": "integer", "description": "Second argument"},
                    "arg_c": {"type": "boolean", "description": "Third argument"},
                    "arg_d": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["arg_a", "arg_b"],
            },
        })
    q = ("Given the user history below, please decide whether to call any function "
         "or respond directly. " + " ".join([
             f"User has previously asked about topic_{i} on day {i}." for i in range(40)
         ]))
    return (q, fns)


# ─── BFCL real-prompt sampler ───────────────────────────────────────────────


BFCL_DATA_DIR = Path("data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")
BFCL_CATEGORIES = [
    "simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
    "live_irrelevance",
]


def load_bfcl_samples():
    """Load BFCL v4 samples (cleaned to the (query, functions) tuple form
    used by build_prompt). Reproduces collect_hidden_states.py:load_bfcl_samples
    minus the labels/ids machinery."""
    samples = []
    for category in BFCL_CATEGORIES:
        path = BFCL_DATA_DIR / f"BFCL_v4_{category}.json"
        if not path.exists():
            continue
        with open(path) as f:
            entries = [json.loads(line) for line in f if line.strip()]
        for entry in entries:
            q = entry["question"]
            if isinstance(q, list) and q and isinstance(q[0], list):
                msgs = q[0]
            elif isinstance(q, list) and q and isinstance(q[0], dict):
                msgs = q
            else:
                msgs = [{"role": "user", "content": str(q)}]
            text = " ".join(m.get("content", "") for m in msgs if m.get("role") == "user")
            samples.append({
                "id": entry["id"],
                "category": category,
                "query": text,
                "functions": entry.get("function", []),
            })
    samples.sort(key=lambda s: s["id"])  # deterministic order
    return samples


def pick_bfcl_buckets(tokenizer, template, samples, n_per_bucket=10,
                      buckets=((50, 150), (150, 350), (350, 800), (800, 2048))):
    """Pick `n_per_bucket` BFCL prompts in each token-length bucket.
    Returns dict bucket_name -> list of (prompt_text, prompt_token_count, sample_id).
    """
    out: dict[str, list] = {}
    bucket_names = ["short", "medium", "long", "xlong"][: len(buckets)]
    for (lo, hi), name in zip(buckets, bucket_names):
        out[name] = []
    for s in samples:
        prompt = build_prompt(tokenizer, template, s["query"], s["functions"])
        n_tok = int(tokenizer(prompt, return_tensors="pt", truncation=False,
                              add_special_tokens=False)["input_ids"].shape[1])
        for (lo, hi), name in zip(buckets, bucket_names):
            if lo <= n_tok < hi and len(out[name]) < n_per_bucket:
                out[name].append((prompt, n_tok, s["id"]))
                break
    return out


def main():
    parser = argparse.ArgumentParser(description="End-to-end probe vs generation latency")
    parser.add_argument(
        "--model", required=True, help="HF model id (e.g. meta-llama/Llama-3.2-3B-Instruct)"
    )
    parser.add_argument("--h5", required=True, help="HDF5 with hidden states (for probe training)")
    parser.add_argument(
        "--layer", type=int, required=True, help="Probe layer (matches main results)"
    )
    parser.add_argument("--template", choices=["sysprompt", "native"], default="sysprompt")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gen-max-tokens", type=int, default=128)
    parser.add_argument("--probe-runs", type=int, default=100)
    parser.add_argument("--gen-runs", type=int, default=50)
    parser.add_argument("--probe-warmup", type=int, default=10)
    parser.add_argument("--gen-warmup", type=int, default=5)
    parser.add_argument("--canonical-prompt", choices=["short", "medium", "long"],
                        default="short",
                        help="Which prompt builder to use for the canonical "
                             "§8.1/§13.3 number (short ~83 tok, medium ~340 tok, "
                             "long ~2048 tok). Default: short to match prior reporting.")
    parser.add_argument("--canonical-prompt-target-tokens", type=int, default=None,
                        help="Optional: pad query with filler text to reach this "
                             "token count (only useful if 'short' is too short).")
    parser.add_argument("--bfcl-buckets", action="store_true",
                        help="Also measure latency on real BFCL prompts in length buckets "
                             "(real prompts give the reviewer-defensible measure).")
    parser.add_argument("--bfcl-per-bucket", type=int, default=10,
                        help="How many real BFCL prompts to sample per bucket.")
    parser.add_argument("--output-token-axis", nargs="*", type=int,
                        default=[32, 128, 256, 512],
                        help="max_new_tokens values to sweep (probe constant, gen linear). "
                             "Set to empty to skip.")
    args = parser.parse_args()
    set_deterministic_seed(42)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    console.print(
        f"[bold magenta]PIPELINE LATENCY: {args.model} (layer {args.layer})[/bold magenta]"
    )

    # Load tokenizer + model
    console.print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Match the single-turn extraction pipeline: chat template emits BOS, so
    # avoid double-BOS in the timed pipeline (probe trained on single-BOS
    # inputs); left-truncate so the last position is the assistant prefix.
    tokenizer.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device,
    )
    model.eval()
    console.print(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Train the probe on the cached H5 hidden states.
    console.print(f"\nTraining probe on layer {args.layer}...")
    with h5py.File(args.h5, "r") as f:
        hidden_dim = int(f.attrs["hidden_dim"])
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        X = f["hidden_last"][:, args.layer, :]
    train_idx, val_idx, _ = stratified_split(cats, labels, seed=42)
    probe = train_linear_probe(X[train_idx], labels[train_idx],
                               X[val_idx], labels[val_idx],
                               hidden_dim, args.device, seed=42)

    # Build canonical prompt from the requested builder.
    builders = {
        "short": short_prompt_inputs,
        "medium": medium_prompt_inputs,
        "long": long_prompt_inputs,
    }
    base_q, fns = builders[args.canonical_prompt]()
    canonical = build_prompt(tokenizer, args.template, base_q, fns)
    canonical_toks = int(tokenizer(canonical, return_tensors="pt",
                                   add_special_tokens=False)["input_ids"].shape[1])
    if args.canonical_prompt_target_tokens is not None:
        while canonical_toks < args.canonical_prompt_target_tokens - 5:
            base_q = base_q + " Please be concise."
            canonical = build_prompt(tokenizer, args.template, base_q, fns)
            canonical_toks = int(tokenizer(canonical, return_tensors="pt",
                                           add_special_tokens=False)["input_ids"].shape[1])
    console.print(f"  Canonical prompt ({args.canonical_prompt}): {canonical_toks} tokens")

    # ── Headline benchmark: §8.1 / §13.3 ────────────────────────────────────
    console.print(f"\n[bold]Headline benchmark (probe vs generation, ~{canonical_toks} tok)[/bold]")
    probe_stats = time_probe_pipeline(
        tokenizer, model, probe, canonical, args.layer, args.device,
        n_runs=args.probe_runs, warmup=args.probe_warmup,
    )
    gen_stats = time_generation_pipeline(
        tokenizer, model, canonical, args.gen_max_tokens, args.device,
        n_runs=args.gen_runs, warmup=args.gen_warmup,
    )

    speedup_median = round(gen_stats["median"] / probe_stats["median"], 1)
    speedup_mean = round(gen_stats["mean"] / probe_stats["mean"], 1)

    headline = {
        "probe_pipeline_ms": probe_stats,
        "generation_pipeline_ms": gen_stats,
        "speedup_median": speedup_median,
        "speedup_mean": speedup_mean,
        "prompt_tokens": canonical_toks,
        "generate_max_tokens": args.gen_max_tokens,
        "model": args.model,
        "layer": args.layer,
        "template": args.template,
        "device": args.device,
        "method_note": (
            "Both pipelines include tokenize, model forward, and post-processing "
            "(probe: linear+sigmoid; generation: decode). Each run is bracketed by "
            "torch.cuda.synchronize(); both pipelines are warmed up before "
            "measurement. Same prompt, same model, same dtype, same device."
        ),
    }
    with open(out / "full_pipeline_latency.json", "w") as fp:
        json.dump(headline, fp, indent=2)
    console.print(f"  Probe median: {probe_stats['median']:.2f} ms")
    console.print(f"  Gen median:   {gen_stats['median']:.2f} ms")
    console.print(f"  [green]Speedup (median): {speedup_median}×[/green]")

    # ── Latency by sequence length: §13.9 ───────────────────────────────────
    console.print("\n[bold]Latency by sequence length[/bold]")
    rows = {}
    for name, builder in [
        ("short", short_prompt_inputs),
        ("medium", medium_prompt_inputs),
        ("long", long_prompt_inputs),
    ]:
        q, ff = builder()
        prompt = build_prompt(tokenizer, args.template, q, ff)
        ps = time_probe_pipeline(
            tokenizer, model, probe, prompt, args.layer, args.device,
            n_runs=max(args.probe_runs // 2, 30),
            warmup=args.probe_warmup,
        )
        gs = time_generation_pipeline(
            tokenizer, model, prompt, args.gen_max_tokens, args.device,
            n_runs=max(args.gen_runs // 2, 20),
            warmup=args.gen_warmup,
        )
        rows[name] = {
            "seq_len": ps["prompt_tokens"],
            "probe_ms": ps,
            "gen_ms": gs,
            "speedup_median": round(gs["median"] / ps["median"], 1),
        }

    by_seqlen = {
        "model": args.model,
        "layer": args.layer,
        "template": args.template,
        "device": args.device,
        "results": rows,
    }
    with open(out / "latency_by_seqlen.json", "w") as fp:
        json.dump(by_seqlen, fp, indent=2)

    table = Table(title="Latency vs Sequence Length (synthetic prompts)")
    table.add_column("Prompt")
    table.add_column("Seq len", justify="right")
    table.add_column("Probe (ms)", justify="right")
    table.add_column("Gen (ms)", justify="right")
    table.add_column("Speedup")
    for name in ("short", "medium", "long"):
        r = rows[name]
        table.add_row(
            name, str(r["seq_len"]),
            f"{r['probe_ms']['median']:.1f}",
            f"{r['gen_ms']['median']:.1f}",
            f"{r['speedup_median']}×",
        )
    console.print(table)

    # ── Latency on real BFCL prompts ────────────────────────────────────────
    # The reviewer-defensible measure (vs synthetic prompts).
    if args.bfcl_buckets:
        console.print("\n[bold]Latency on real BFCL prompts[/bold]")
        bfcl_samples = load_bfcl_samples()
        buckets = pick_bfcl_buckets(
            tokenizer, args.template, bfcl_samples,
            n_per_bucket=args.bfcl_per_bucket,
        )
        bfcl_rows: dict = {}
        for bucket_name, prompts_in_bucket in buckets.items():
            if not prompts_in_bucket:
                continue
            ps_lats, gs_lats, seq_lens = [], [], []
            sample_ids = []
            for prompt_text, n_tok, sid in prompts_in_bucket:
                ps = time_probe_pipeline(
                    tokenizer, model, probe, prompt_text, args.layer, args.device,
                    n_runs=max(args.probe_runs // 4, 20),
                    warmup=max(args.probe_warmup // 2, 3),
                )
                gs = time_generation_pipeline(
                    tokenizer, model, prompt_text, args.gen_max_tokens, args.device,
                    n_runs=max(args.gen_runs // 4, 10),
                    warmup=max(args.gen_warmup // 2, 2),
                )
                ps_lats.append(ps["median"])
                gs_lats.append(gs["median"])
                seq_lens.append(n_tok)
                sample_ids.append(sid)
            # Aggregate across samples in bucket: median of medians
            bfcl_rows[bucket_name] = {
                "n_samples": len(prompts_in_bucket),
                "seq_len_median": int(np.median(seq_lens)),
                "seq_len_min": int(min(seq_lens)),
                "seq_len_max": int(max(seq_lens)),
                "probe_ms_median": round(float(np.median(ps_lats)), 2),
                "probe_ms_p25": round(float(np.percentile(ps_lats, 25)), 2),
                "probe_ms_p75": round(float(np.percentile(ps_lats, 75)), 2),
                "gen_ms_median": round(float(np.median(gs_lats)), 2),
                "gen_ms_p25": round(float(np.percentile(gs_lats, 25)), 2),
                "gen_ms_p75": round(float(np.percentile(gs_lats, 75)), 2),
                "speedup_median": round(
                    float(np.median(gs_lats)) / max(float(np.median(ps_lats)), 1e-9), 1
                ),
                "sample_ids": sample_ids,
            }

        table_bfcl = Table(title=f"Latency on real BFCL prompts (n={args.bfcl_per_bucket}/bucket)")
        table_bfcl.add_column("Bucket")
        table_bfcl.add_column("n", justify="right")
        table_bfcl.add_column("Seq len (med)", justify="right")
        table_bfcl.add_column("Probe (ms med)", justify="right")
        table_bfcl.add_column("Gen (ms med)", justify="right")
        table_bfcl.add_column("Speedup")
        for name, r in bfcl_rows.items():
            table_bfcl.add_row(
                name, str(r["n_samples"]), str(r["seq_len_median"]),
                f"{r['probe_ms_median']:.1f}",
                f"{r['gen_ms_median']:.1f}",
                f"{r['speedup_median']}×",
            )
        console.print(table_bfcl)

        with open(out / "latency_bfcl.json", "w") as fp:
            json.dump({
                "model": args.model,
                "layer": args.layer,
                "template": args.template,
                "device": args.device,
                "n_per_bucket": args.bfcl_per_bucket,
                "results": bfcl_rows,
            }, fp, indent=2)

    # ── Latency vs output-token axis ────────────────────────────────────────
    # Probe latency is constant in max_new_tokens (forward pass only);
    # generation is linear in max_new_tokens. Production output lengths
    # (200-500 tok) push speedup well above the 128-token headline.
    if args.output_token_axis:
        console.print("\n[bold]Latency vs output tokens (canonical short prompt)[/bold]")
        output_rows: dict = {}
        # Probe is independent of max_new_tokens — measure once
        probe_const = probe_stats  # already measured above
        for max_new in args.output_token_axis:
            gs = time_generation_pipeline(
                tokenizer, model, canonical, max_new, args.device,
                n_runs=max(args.gen_runs // 2, 20),
                warmup=args.gen_warmup,
            )
            output_rows[int(max_new)] = {
                "max_new_tokens": int(max_new),
                "probe_ms_median": probe_const["median"],
                "gen_ms_median": gs["median"],
                "gen_ms_p95": gs["p95"],
                "speedup_median": round(gs["median"] / max(probe_const["median"], 1e-9), 1),
            }

        table_out = Table(title="Speedup vs output tokens (probe is constant in max_new_tokens)")
        table_out.add_column("max_new_tokens", justify="right")
        table_out.add_column("Probe (ms)", justify="right")
        table_out.add_column("Gen (ms)", justify="right")
        table_out.add_column("Speedup")
        for k, r in sorted(output_rows.items()):
            table_out.add_row(
                str(k),
                f"{r['probe_ms_median']:.1f}",
                f"{r['gen_ms_median']:.1f}",
                f"{r['speedup_median']}×",
            )
        console.print(table_out)

        with open(out / "latency_by_output_tokens.json", "w") as fp:
            json.dump({
                "model": args.model,
                "layer": args.layer,
                "template": args.template,
                "device": args.device,
                "canonical_prompt_tokens": canonical_toks,
                "results": output_rows,
            }, fp, indent=2)

    console.print(f"\n[green]Saved {out}/[/green]")


if __name__ == "__main__":
    main()
