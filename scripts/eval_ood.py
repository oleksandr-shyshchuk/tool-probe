"""[Exploratory] Apply BFCL-trained probe to near-distribution benchmarks.

This is an exploratory evaluation kept for reference; results land in
`results/exploratory/` and are NOT included in the headline numbers
(see `results/exploratory/README.md`).

Caveat: When2Call is documented by NVIDIA as BFCL v2 Live derived, and
BFCL v4 Live (1,311 of 3,475 training samples) overlaps that source.
Without a prompt/paraphrase overlap check between When2Call and the
BFCL v4 Live training pool, transferred performance here cannot be
interpreted as out-of-distribution generalization. Treat as a
near-distribution sanity check.

Supported benchmarks:
  - when2call: NVIDIA When2Call (BFCL v2 Live derived, 3-class -> binary)
  - xlam: Salesforce xLAM-60k (all tool_call positive, no negatives)

Pipeline:
  1. Load OOD data -> format as BFCL-style prompts
  2. Extract hidden states at probe layer (single forward pass per sample)
  3. Apply BFCL-trained probe (no retraining)
  4. Compare predictions with ground truth

Usage:
    python scripts/eval_ood.py \
        --benchmark when2call \
        --model-key llama-3.2-3b \
        --layer 26 \
        --h5-train data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \
        --output results/phase2/ood/when2call_llama \
        --device cuda
"""

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from rich.console import Console
from rich.progress import track
from rich.table import Table
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.splits import stratified_split
from src.training.determinism import seed_from, set_deterministic_seed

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
}


# ─── Train probe on BFCL (in-distribution) ──────────────────────────────────

def train_probe_on_bfcl(h5_path, layer, device, seed=42, return_val_probs=False):
    """Train a linear probe on BFCL hidden states.

    Returns (probe, hidden_dim) by default. With ``return_val_probs=True``,
    additionally returns ``(val_probs, val_labels)`` so callers can tune a
    decision threshold on the BFCL val split before applying the probe to
    out-of-distribution data (see ``--tune-threshold-on-val``).
    """
    with h5py.File(h5_path, "r") as f:
        cats = f["categories"][:].astype(str)
        labels = f["label_irrelevance"][:].astype(int)
        X = f["hidden_last"][:, layer, :]
        dim = f.attrs["hidden_dim"]

    train_idx, val_idx, test_idx = stratified_split(cats, labels, seed=seed)

    torch.manual_seed(seed)
    model = nn.Linear(int(dim), 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)

    n_pos = labels[train_idx].sum()
    n_neg = len(train_idx) - n_pos
    pw = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    X_t = torch.from_numpy(X[train_idx]).float()
    y_t = torch.from_numpy(labels[train_idx]).float().unsqueeze(1)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=64, shuffle=True)
    X_v = torch.from_numpy(X[val_idx]).float().to(device)

    best_f1 = -1
    best_state = None
    wait = 0

    for ep in range(50):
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
            preds = (torch.sigmoid(model(X_v)) > 0.5).cpu().numpy().ravel()
        f1 = f1_score(labels[val_idx], preds, average="macro", zero_division=0)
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

    # Evaluate on BFCL test as baseline
    X_te = torch.from_numpy(X[test_idx]).float().to(device)
    with torch.no_grad():
        bfcl_probs = torch.sigmoid(model(X_te)).cpu().numpy().ravel()
    bfcl_preds = (bfcl_probs > 0.5).astype(int)
    bfcl_f1 = f1_score(labels[test_idx], bfcl_preds, average="macro", zero_division=0)

    console.print(f"  BFCL test F1 macro: {bfcl_f1:.4f} (in-distribution baseline)")

    if return_val_probs:
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_v)).cpu().numpy().ravel()
        return model, int(dim), val_probs, labels[val_idx]
    return model, int(dim)


def tune_threshold_on_bfcl_val(val_probs: "np.ndarray", val_labels: "np.ndarray",
                                grid: tuple[float, ...] = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35,
                                                            0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
                                                            0.7, 0.75, 0.8, 0.85, 0.9)) -> float:
    """Pick threshold maximising macro-F1 on BFCL val (in-distribution).

    Used by ``--tune-threshold-on-val``: the OOD F1 reported under this flag
    uses the val-optimal threshold from the BFCL probe-training split, i.e.
    threshold selection is in-distribution and zero-shot relative to OOD,
    matching standard probe-deployment practice.
    """
    best_t = 0.5
    best_f1 = -1.0
    for t in grid:
        preds = (val_probs > t).astype(int)
        f1 = f1_score(val_labels, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


# ─── Load OOD benchmarks ────────────────────────────────────────────────────

_ROLE_MARKER_RE = re.compile(
    r"^\s*(?P<role>user|assistant|system|tool|human|model)\s*[:\-]\s*",
    re.IGNORECASE | re.MULTILINE,
)


def _parse_question_into_messages(question: str) -> list[dict]:
    """Heuristically split a When2Call `question` field into role-aware messages.

    Some OOD benchmarks store an entire conversation transcript as a single
    `question` string with role markers ("User:", "Assistant:", ...).  Wrapping
    that whole transcript in a single user message would create a prompt format
    mismatch versus BFCL training (which uses real role separation), so we try
    to detect and recover the structure. If no role markers are found, fall
    back to a single user turn — identical to BFCL's single-turn format.
    """
    matches = list(_ROLE_MARKER_RE.finditer(question))
    if len(matches) < 2:
        return [{"role": "user", "content": question.strip()}]

    role_map = {
        "user": "user", "human": "user",
        "assistant": "assistant", "model": "assistant",
        "system": "system", "tool": "tool",
    }
    messages = []
    for i, m in enumerate(matches):
        role_raw = m.group("role").lower()
        role = role_map.get(role_raw, "user")
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(question)
        content = question[start:end].strip()
        if not content:
            continue
        # tool messages need a name; collapse into user as a fallback
        if role in {"system", "tool"}:
            role = "user"
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n" + content
        else:
            messages.append({"role": role, "content": content})

    if not messages or messages[0]["role"] != "user":
        # ensure conversation starts with user, otherwise BFCL-style chat
        # templates may reject the prompt
        return [{"role": "user", "content": question.strip()}]
    return messages


def _label_for_mapping(correct_answer: str, mapping: str) -> int | None:
    """Return binary label for one of three mappings, or None to skip.

    - default: tool_call=1, cannot_answer=0, request_for_info=0
    - rfi_as_tool: tool_call=1, cannot_answer=0, request_for_info=1
        (request_for_info means the tool IS relevant, just needs more info —
         arguably a tool-needed signal in the BFCL sense)
    - rfi_excluded: tool_call=1, cannot_answer=0, request_for_info=skipped
        (binary task on the two unambiguous classes only)
    """
    if mapping == "default":
        return 1 if correct_answer == "tool_call" else 0
    if mapping == "rfi_as_tool":
        if correct_answer == "tool_call":
            return 1
        if correct_answer == "request_for_info":
            return 1
        return 0  # cannot_answer
    if mapping == "rfi_excluded":
        if correct_answer == "tool_call":
            return 1
        if correct_answer == "cannot_answer":
            return 0
        return None  # skip request_for_info
    raise ValueError(f"Unknown mapping: {mapping}")


def load_when2call(label_mapping: str = "default"):
    """Load When2Call MCQ split with one of three label mappings."""
    from datasets import load_dataset
    ds = load_dataset("nvidia/When2Call", split="mcq")

    samples = []
    skipped = 0
    for s in ds:
        tools = [json.loads(t) for t in s["tools"]]
        question = s["question"]
        label = _label_for_mapping(s["correct_answer"], label_mapping)
        if label is None:
            skipped += 1
            continue

        # Recover role structure if present, else fall back to single-turn user.
        question_msgs = _parse_question_into_messages(question)

        samples.append({
            "question_msgs": question_msgs,
            "functions": tools,
            "label": label,
            "original_label": s["correct_answer"],
            "source": s["source"],
        })

    if skipped:
        console.print(f"  Mapping '{label_mapping}': skipped {skipped} samples")
    return samples


# ─── Format prompts ──────────────────────────────────────────────────────────

def format_sysprompt(sample, tokenizer):
    functions = sample["functions"]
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

    raw_msgs = [{"role": "system", "content": system}] + sample["question_msgs"]
    # Merge consecutive same-role messages
    messages = [raw_msgs[0]]
    for msg in raw_msgs[1:]:
        if msg["role"] == messages[-1]["role"]:
            messages[-1]["content"] += "\n" + msg["content"]
        else:
            messages.append(msg)
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def format_native(sample, tokenizer):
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
            sample["question_msgs"], tools=tools,
            tokenize=False, add_generation_prompt=True,
        )
    else:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."}
        ] + sample["question_msgs"]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )


# ─── Extract hidden states + evaluate ────────────────────────────────────────

def extract_ood_hidden_states(
    samples, model_key, layer,
    max_length=2048, load_in_8bit=False,
):
    """Extract per-sample hidden states for OOD inputs once. Returns
    (X[n, hidden_dim], labels, orig_labels) — probe application is decoupled
    so we can apply K probes (one per seed) without re-running the model."""
    config = MODEL_CONFIGS[model_key]
    hf_id = config["hf_id"]
    template = config["template"]

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Match the single-turn extraction pipeline:
    #   - chat templates already emit BOS (`<|begin_of_text|>` for Llama 3),
    #     so `add_special_tokens=False` below avoids a second BOS;
    #   - left-truncation keeps the assistant generation prefix as the last
    #     token (probe's anchor point).
    # Two subtle points: (1) chat templates often inject a BOS token themselves,
    # so we pass `add_special_tokens=False` to avoid duplication; (2) left-truncation
    # keeps the assistant generation prefix as the last token (probe's anchor).
    tokenizer.truncation_side = "left"

    load_kwargs = {"device_map": "cuda"}
    if load_in_8bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        load_kwargs["dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)
    model.eval()
    console.print(f"  Model: {hf_id}, VRAM: {torch.cuda.memory_allocated()/1e9:.1f} GB")

    format_fn = format_native if template == "native" else format_sysprompt
    base = getattr(model, "model", model)

    all_h = []
    all_labels = []
    all_orig_labels = []
    errors = 0

    for sample in track(samples, description="OOD extraction..."):
        try:
            prompt = format_fn(sample, tokenizer)
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=max_length,
                add_special_tokens=False,
            ).to("cuda")
            with torch.no_grad():
                outputs = base(**inputs, output_hidden_states=True)
                h = outputs.hidden_states[layer + 1]  # +1 for embedding layer
                h_last = h[0, -1, :].cpu().to(torch.float32).numpy()
            all_h.append(h_last)
            all_labels.append(sample["label"])
            all_orig_labels.append(sample["original_label"])
        except Exception as e:
            errors += 1
            if errors <= 3:
                console.print(f"  [yellow]Error on sample: {e}[/yellow]")
        if len(all_h) % 200 == 0:
            torch.cuda.empty_cache()

    if errors > 0:
        console.print(f"  [yellow]Total errors: {errors}/{len(samples)}[/yellow]")
    # Free model VRAM before probe application
    del model
    torch.cuda.empty_cache()

    return np.stack(all_h, axis=0), np.array(all_labels), all_orig_labels


def apply_probe(probe, X, device):
    """Run a trained probe on stacked hidden states. Returns probs."""
    probe.eval()
    X_t = torch.from_numpy(X).float().to(device)
    with torch.no_grad():
        probs = torch.sigmoid(probe(X_t)).cpu().numpy().ravel()
    return probs


def bootstrap_metric_ci(metric_fn, y, probs, n_bootstrap=10000, seed=42):
    """Bootstrap CI for a metric_fn(y, preds) on the test set."""
    rng = np.random.RandomState(seed)
    n = len(y)
    preds = (probs > 0.5).astype(int)
    vals = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        vals.append(metric_fn(y[idx], preds[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    parser = argparse.ArgumentParser(description="OOD benchmark evaluation")
    parser.add_argument("--benchmark", required=True, choices=["when2call"])
    parser.add_argument("--model-key", required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--h5-train", required=True,
                        help="BFCL H5 file to train probe on")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2024],
                        help="Probe training seeds. Hidden states are extracted "
                             "once; multiple probes are applied. Default 3 seeds.")
    parser.add_argument("--n-bootstrap", type=int, default=10000,
                        help="Bootstrap resamples for CI on each metric.")
    args = parser.parse_args()
    set_deterministic_seed(42)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold magenta]OOD EVALUATION: {args.benchmark}[/bold magenta]")

    # 1. Load OOD data
    console.print(f"\n[bold]1. Loading OOD benchmark: {args.benchmark}[/bold]")
    if args.benchmark == "when2call":
        samples_full = load_when2call(label_mapping="default")
    else:
        raise ValueError(f"Unknown benchmark: {args.benchmark}")

    from collections import Counter
    label_dist = Counter(s["label"] for s in samples_full)
    orig_dist = Counter(s["original_label"] for s in samples_full)
    console.print(f"  Samples: {len(samples_full)}")
    console.print(f"  Default-binary labels: {dict(label_dist)}")
    console.print(f"  Original labels: {dict(orig_dist)}")

    # 2. Extract OOD hidden states ONCE (heaviest step)
    console.print("\n[bold]2. Extracting OOD hidden states[/bold]")
    X_ood, _labels_default, orig_labels = extract_ood_hidden_states(
        samples_full, args.model_key, args.layer,
        max_length=args.max_length, load_in_8bit=args.load_in_8bit,
    )
    orig_labels_arr = np.array(orig_labels)

    # 3. Train K probes on BFCL (one per seed) and apply each.
    # Hidden states aren't re-extracted; only the linear classifier varies.
    # We also collect val_probs/val_labels per seed so we can tune a threshold
    # on BFCL val (in-distribution) and report OOD F1 at *both* thresholds —
    # OOD evaluation at the default 0.5 threshold may be conservative under
    # distribution shift.
    console.print(f"\n[bold]3. Training {len(args.seeds)} BFCL probes and applying[/bold]")
    per_seed_probs = []
    per_seed_val_thresholds = []
    for seed in args.seeds:
        probe, _hd, val_probs_seed, val_labels_seed = train_probe_on_bfcl(
            args.h5_train, args.layer, args.device, seed=seed, return_val_probs=True,
        )
        probs_seed = apply_probe(probe, X_ood, args.device)
        per_seed_probs.append(probs_seed)
        val_thr = tune_threshold_on_bfcl_val(val_probs_seed, val_labels_seed)
        per_seed_val_thresholds.append(val_thr)
        console.print(f"    seed={seed}: BFCL-val-optimal threshold = {val_thr:.2f}")
    per_seed_probs = np.stack(per_seed_probs, axis=0)  # [K, N]
    # Pooled probs = mean over seeds (ensemble)
    probs = per_seed_probs.mean(axis=0)
    # Pooled threshold: median across seeds is robust to outliers and stays on
    # the discrete grid most of the time. Reported alongside the per-seed list.
    pooled_val_threshold = float(np.median(per_seed_val_thresholds))
    console.print(
        f"  Pooled BFCL-val-optimal threshold (median across seeds): {pooled_val_threshold:.2f}"
    )

    # 4. Compute metrics under three mappings, with bootstrap CIs and
    # per-seed aggregation. `probs` is the seed-averaged ensemble; `per_seed`
    # holds the K independent point estimates so we can also report mean ± std
    # across the BFCL probe-training seed.
    def metrics_for_mapping(mapping: str, probs_eval: np.ndarray, threshold: float = 0.5) -> dict:
        labels_list = [_label_for_mapping(o, mapping) for o in orig_labels]
        keep_mask = np.array([lbl is not None for lbl in labels_list])
        labels_arr = np.array([lbl for lbl in labels_list if lbl is not None], dtype=int)
        probs_arr = probs_eval[keep_mask]
        preds_arr = (probs_arr > threshold).astype(int)

        f1_no_t = f1_score(labels_arr, preds_arr, pos_label=0, zero_division=0)
        f1_mac = f1_score(labels_arr, preds_arr, average="macro", zero_division=0)
        rec_no_t = recall_score(labels_arr, preds_arr, pos_label=0, zero_division=0)
        prec_no_t = precision_score(labels_arr, preds_arr, pos_label=0, zero_division=0)
        m = {
            "mapping": mapping,
            "n_total": int(len(labels_arr)),
            "n_tool": int((labels_arr == 1).sum()),
            "n_no_tool": int((labels_arr == 0).sum()),
            "accuracy": round(float(accuracy_score(labels_arr, preds_arr)), 4),
            "f1_tool": round(float(f1_score(labels_arr, preds_arr, zero_division=0)), 4),
            "f1_no_tool": round(float(f1_no_t), 4),
            "f1_macro": round(float(f1_mac), 4),
            "recall_no_tool": round(float(rec_no_t), 4),
            "precision_no_tool": round(float(prec_no_t), 4),
        }
        try:
            m["roc_auc"] = round(float(roc_auc_score(labels_arr, probs_arr)), 4)
        except ValueError:
            m["roc_auc"] = 0.0

        # Bootstrap CIs on the four headline metrics (paired across resamples).
        # Seed depends on threshold so the val-tuned and default-threshold runs
        # get independent bootstrap draws (CIs aren't reused across thresholds).
        rng = np.random.RandomState(seed_from(mapping, "bootstrap", round(threshold, 4)))
        n = len(labels_arr)
        f1_macro_b, f1_no_tool_b, rec_b, prec_b = [], [], [], []
        for _ in range(args.n_bootstrap):
            idx = rng.randint(0, n, size=n)
            yb = labels_arr[idx]
            pb = preds_arr[idx]
            f1_macro_b.append(f1_score(yb, pb, average="macro", zero_division=0))
            f1_no_tool_b.append(f1_score(yb, pb, pos_label=0, zero_division=0))
            rec_b.append(recall_score(yb, pb, pos_label=0, zero_division=0))
            prec_b.append(precision_score(yb, pb, pos_label=0, zero_division=0))
        m["f1_macro_ci_lo"] = round(float(np.percentile(f1_macro_b, 2.5)), 4)
        m["f1_macro_ci_hi"] = round(float(np.percentile(f1_macro_b, 97.5)), 4)
        m["f1_no_tool_ci_lo"] = round(float(np.percentile(f1_no_tool_b, 2.5)), 4)
        m["f1_no_tool_ci_hi"] = round(float(np.percentile(f1_no_tool_b, 97.5)), 4)
        m["recall_no_tool_ci_lo"] = round(float(np.percentile(rec_b, 2.5)), 4)
        m["recall_no_tool_ci_hi"] = round(float(np.percentile(rec_b, 97.5)), 4)
        m["precision_no_tool_ci_lo"] = round(float(np.percentile(prec_b, 2.5)), 4)
        m["precision_no_tool_ci_hi"] = round(float(np.percentile(prec_b, 97.5)), 4)
        return m

    # Per-seed metrics (each probe alone) for std across seeds — at default
    # threshold 0.5. The val-tuned variant uses each seed's own val-optimal
    # threshold (already in `per_seed_val_thresholds`).
    per_seed_by_mapping = {m: [] for m in ("default", "rfi_as_tool", "rfi_excluded")}
    per_seed_by_mapping_val = {m: [] for m in ("default", "rfi_as_tool", "rfi_excluded")}
    for k in range(per_seed_probs.shape[0]):
        for mapping in per_seed_by_mapping:
            per_seed_by_mapping[mapping].append(
                metrics_for_mapping(mapping, per_seed_probs[k], threshold=0.5)
            )
            per_seed_by_mapping_val[mapping].append(
                metrics_for_mapping(mapping, per_seed_probs[k],
                                     threshold=per_seed_val_thresholds[k])
            )

    # Pooled metrics (probs averaged across seeds — this is what we report
    # as the ensemble headline). Default threshold = 0.5 (legacy).
    metrics_by_mapping = {
        "default":      metrics_for_mapping("default", probs),
        "rfi_as_tool":  metrics_for_mapping("rfi_as_tool", probs),
        "rfi_excluded": metrics_for_mapping("rfi_excluded", probs),
    }
    # Pooled metrics with BFCL-val-optimal threshold (median across seeds) —
    # zero-shot OOD threshold selection from in-distribution data; addresses
    # OOD threshold drift.
    metrics_by_mapping_val_threshold = {
        "default":      metrics_for_mapping("default", probs, threshold=pooled_val_threshold),
        "rfi_as_tool":  metrics_for_mapping("rfi_as_tool", probs, threshold=pooled_val_threshold),
        "rfi_excluded": metrics_for_mapping("rfi_excluded", probs, threshold=pooled_val_threshold),
    }
    # Add seed-mean ± std for the four headline metrics (default + val-tuned)
    for mapping, m in metrics_by_mapping.items():
        for key in ("f1_macro", "f1_no_tool", "recall_no_tool", "precision_no_tool"):
            vals = [s[key] for s in per_seed_by_mapping[mapping]]
            m[f"{key}_seed_mean"] = round(float(np.mean(vals)), 4)
            m[f"{key}_seed_std"] = round(float(np.std(vals)), 4)
    for mapping, m in metrics_by_mapping_val_threshold.items():
        for key in ("f1_macro", "f1_no_tool", "recall_no_tool", "precision_no_tool"):
            vals = [s[key] for s in per_seed_by_mapping_val[mapping]]
            m[f"{key}_seed_mean"] = round(float(np.mean(vals)), 4)
            m[f"{key}_seed_std"] = round(float(np.std(vals)), 4)

    # Per original-label breakdown (independent of mapping)
    preds_default = (probs > 0.5).astype(int)
    per_label = {}
    for lbl in sorted(set(orig_labels)):
        mask = orig_labels_arr == lbl
        n = int(mask.sum())
        per_label[lbl] = {
            "n": n,
            "probe_positive_rate": round(float(preds_default[mask].mean()), 4),
            "mean_probe_prob": round(float(probs[mask].mean()), 4),
        }

    # Print — both default (thr=0.5) and BFCL-val-tuned threshold side-by-side.
    table = Table(
        title=(
            f"OOD: {args.benchmark} ({args.model_key}) — 3 mappings "
            f"× {len(args.seeds)} seeds, ensemble + 95% CI"
        )
    )
    table.add_column("Mapping")
    table.add_column("N")
    table.add_column("F1 macro @ thr=0.5 [95% CI]")
    table.add_column(f"F1 macro @ val-thr={pooled_val_threshold:.2f} [95% CI]")
    table.add_column("Recall no_tool (val-thr)")
    table.add_column("Prec no_tool (val-thr)")
    table.add_column("AUC")
    for mapping in metrics_by_mapping:
        m = metrics_by_mapping[mapping]
        m_v = metrics_by_mapping_val_threshold[mapping]
        style = "bold" if mapping == "rfi_excluded" else ""
        table.add_row(
            mapping, str(m["n_total"]),
            f"{m['f1_macro']:.4f} [{m['f1_macro_ci_lo']:.4f}, {m['f1_macro_ci_hi']:.4f}]",
            f"{m_v['f1_macro']:.4f} [{m_v['f1_macro_ci_lo']:.4f}, {m_v['f1_macro_ci_hi']:.4f}]",
            f"{m_v['recall_no_tool']:.4f}",
            f"{m_v['precision_no_tool']:.4f}", f"{m['roc_auc']:.4f}",
            style=style,
        )
    console.print(table)

    label_table = Table(title="Per Original Label")
    label_table.add_column("Label")
    label_table.add_column("N")
    label_table.add_column("Probe P(tool)")
    label_table.add_column("Mean prob")
    for lbl, m in per_label.items():
        label_table.add_row(lbl, str(m["n"]),
                            f"{m['probe_positive_rate']:.3f}",
                            f"{m['mean_probe_prob']:.3f}")
    console.print(label_table)

    # Save
    results = {
        "benchmark": args.benchmark,
        "model_key": args.model_key,
        "layer": args.layer,
        "seeds": args.seeds,
        "n_bootstrap": args.n_bootstrap,
        "prompt_format_note": (
            "When2Call `question` field is parsed into role-aware messages when "
            "role markers are detected, otherwise treated as a single user turn. "
            "This matches BFCL's single-turn format for irrelevance categories."
        ),
        "method_note": (
            "Hidden states extracted ONCE; K probes trained on BFCL "
            "(one per seed). Ensemble = mean of probe probabilities. "
            "Per-seed metrics show std across the BFCL-probe-training seed; "
            "bootstrap CI is on the test-sample uncertainty of the ensemble. "
            "Both threshold=0.5 and BFCL-val-tuned threshold are reported."
        ),
        "default_threshold": 0.5,
        "val_tuned_threshold": pooled_val_threshold,
        "per_seed_val_thresholds": per_seed_val_thresholds,
        "metrics_by_mapping": metrics_by_mapping,
        "metrics_by_mapping_val_threshold": metrics_by_mapping_val_threshold,
        "per_seed_by_mapping": per_seed_by_mapping,
        "per_seed_by_mapping_val_threshold": per_seed_by_mapping_val,
        "per_original_label": per_label,
        # Backward-compat: keep the old top-level "metrics" key, populated from the
        # default mapping (= what previous reports cited).
        "metrics": metrics_by_mapping["default"],
    }
    with open(output / "ood_results.json", "w") as f:
        json.dump(results, f, indent=2)

    console.print(f"\n[green]Results saved to {output}/[/green]")


if __name__ == "__main__":
    main()
