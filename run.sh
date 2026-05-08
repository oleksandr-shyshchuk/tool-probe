#!/usr/bin/env bash
# Interactive reproduction pipeline for tool-probe.
#
# Walks through every stage of the experimental pipeline with a y/n prompt
# at each step. Steps that have already produced output are auto-skipped.
#
# Usage:
#   ./run.sh             # interactive (default)
#   ./run.sh --yes       # answer "yes" to every prompt
#   ./run.sh --dry-run   # print commands but don't execute
#   ./run.sh --skip-lora # skip the LoRA fine-tune pipeline (Steps 22-28)
#
# See docs/reproduction.md for hardware requirements and gotchas.
# See docs/results.md for which results each step produces.

set -euo pipefail

# ─── Settings ────────────────────────────────────────────────────────────────

ASSUME_YES=0
DRY_RUN=0
SKIP_LORA=0
for arg in "$@"; do
  case "$arg" in
    -y|--yes) ASSUME_YES=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --skip-lora) SKIP_LORA=1 ;;
    -h|--help)
      grep '^#' "$0" | head -16 | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown flag: $arg"; exit 1 ;;
  esac
done

# Force PYTHONHASHSEED for any python invocation in this script
export PYTHONHASHSEED=0

# ─── Pretty printing ─────────────────────────────────────────────────────────

if [[ -t 1 ]]; then
  BOLD=$'\033[1m'; CYAN=$'\033[36m'; GREEN=$'\033[32m'
  YELLOW=$'\033[33m'; RED=$'\033[31m'; DIM=$'\033[2m'; RESET=$'\033[0m'
else
  BOLD=''; CYAN=''; GREEN=''; YELLOW=''; RED=''; DIM=''; RESET=''
fi

step_no=0
section() {
  step_no=$((step_no + 1))
  echo
  echo "${BOLD}${CYAN}── Step ${step_no}: $* ──${RESET}"
}

note() { echo "${DIM}$*${RESET}"; }
ok()   { echo "${GREEN}✓${RESET} $*"; }
skip() { echo "${YELLOW}⊘${RESET} $* ${DIM}(already done — skipping)${RESET}"; }
warn() { echo "${YELLOW}⚠${RESET} $*"; }
fail() { echo "${RED}✗${RESET} $*"; }

ask() {
  local prompt="$1"
  if [[ $ASSUME_YES -eq 1 ]]; then
    echo "${BOLD}?${RESET} ${prompt} ${DIM}[y/N] -> yes (--yes)${RESET}"
    return 0
  fi
  read -rp "${BOLD}?${RESET} ${prompt} [y/N] " ans
  [[ "$ans" =~ ^[Yy]$ ]]
}

run() {
  # run <description> <output-path-to-check> -- <command...>
  local desc="$1"; shift
  local output="$1"; shift
  [[ "$1" == "--" ]] && shift

  if [[ -n "$output" && -e "$output" ]]; then
    skip "$desc"
    return 0
  fi
  if ! ask "$desc?"; then
    note "skipped by user"
    return 0
  fi
  note "$ $*"
  if [[ $DRY_RUN -eq 1 ]]; then
    return 0
  fi
  "$@"
  ok "$desc"
}

# ─── Prerequisites ───────────────────────────────────────────────────────────

section "Check prerequisites"

if ! command -v uv >/dev/null; then
  fail "'uv' not found. Install via: curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi
ok "uv found ($(uv --version))"

if [[ ! -f .env ]]; then
  warn ".env not found"
  if ask "Copy .env.example → .env? (you'll need to fill HF_TOKEN)"; then
    [[ $DRY_RUN -eq 0 ]] && cp .env.example .env
    note "Edit .env to add your HF_TOKEN, then re-run this script"
    [[ $DRY_RUN -eq 0 ]] && exit 0
  else
    fail ".env required to proceed"
    [[ $DRY_RUN -eq 0 ]] && exit 1
  fi
fi
ok ".env present (or dry-run)"

# ─── 1. Install dependencies ─────────────────────────────────────────────────

section "Install Python dependencies"
run "uv sync (install .venv from uv.lock)" \
    ".venv" \
    -- uv sync --extra dev

# ─── 2. Smoke test ───────────────────────────────────────────────────────────

section "Smoke-test GPU + PyTorch"
if ask "Run scripts/smoke_test.py?"; then
  if [[ $DRY_RUN -eq 0 ]]; then
    uv run python scripts/smoke_test.py
  else
    note "$ uv run python scripts/smoke_test.py"
  fi
fi

# ─── 3. Download datasets ────────────────────────────────────────────────────

section "Download datasets (BFCL v4, xLAM, Glaive, When2Call)"
run "Download datasets to data/raw/" \
    "data/raw/gorilla" \
    -- uv run python scripts/download_data.py

# ─── 4. Hidden-state extraction (6 configs) ──────────────────────────────────

section "Hidden-state extraction (6 configs, ~3.5–9 min each)"

extract() {
  local key="$1"
  local extra="$2"
  local out="data/hidden_states/${key}/bfcl_v4.h5"
  run "Extract hidden states for ${key}" "$out" -- \
      uv run python scripts/collect_hidden_states.py \
        --model-key "$key" --output "$out" $extra
}

extract llama-3.2-3b ""
extract qwen2.5-3b-native ""
extract qwen2.5-3b-sysprompt ""           # for cross-template (§3)
extract phi-3.5-mini ""
extract qwen2.5-7b-native "--cpu-offload"  # 7B requires CPU offload on 16GB
extract mistral-7b "--cpu-offload"

# ─── 5. Splits ───────────────────────────────────────────────────────────────

section "Save canonical train/val/test splits"
run "Save splits (sample-id-stable, deterministic)" \
    "data/splits/bfcl_v4_splits.npz" \
    -- uv run python scripts/save_splits.py

# ─── 6. BFCL baseline generation ─────────────────────────────────────────────

section "BFCL baseline generation (zero-shot, ~30 min per model)"
note "Produces the §1 generation comparison numbers (probe vs free-sample gen)"

baseline() {
  local key="$1"; local hf="$2"
  local out="results/baseline/${key}/results.json"
  run "BFCL baseline (zero-shot) for ${key}" "$out" -- \
      uv run python scripts/run_baseline.py \
        --model "$hf" \
        --bfcl-dir data/raw/gorilla/berkeley-function-call-leaderboard/bfcl_eval \
        --output "results/baseline/${key}"
}

baseline llama-3.2-3b           "meta-llama/Llama-3.2-3B-Instruct"
baseline qwen2.5-3b-native      "Qwen/Qwen2.5-3B-Instruct"

# ─── 7. Layer sweep ──────────────────────────────────────────────────────────

section "Layer sweep (per model, ~10 min each)"

sweep() {
  local key="$1"
  local out="results/phase1/${key}/layer_sweep.csv"
  run "Layer sweep for ${key}" "$out" -- \
      uv run python scripts/sweep_layers.py \
        --h5 "data/hidden_states/${key}/bfcl_v4.h5" --output "$out"
}

sweep llama-3.2-3b
sweep qwen2.5-3b-native
sweep qwen2.5-3b-sysprompt
sweep phi-3.5-mini

# ─── 8. Architecture comparison ──────────────────────────────────────────────

section "Architecture comparison (linear vs MLP vs multi-layer concat)"

arch() {
  local key="$1"; local layers="$2"
  local out="results/phase1/${key}/arch_comparison.csv"
  run "Architecture comparison for ${key} (layers ${layers})" "$out" -- \
      uv run python scripts/compare_architectures.py \
        --h5 "data/hidden_states/${key}/bfcl_v4.h5" \
        --layers $layers --output "$out"
}

arch llama-3.2-3b "15 22 26"
arch qwen2.5-3b-native "20 24 28"

# ─── 9. Probe robustness ─────────────────────────────────────────────────────

section "Probe robustness (k-fold CV, group-split, cross-template, ~20 min)"
run "Probe robustness suite (Llama + Qwen)" \
    "results/phase1/robustness/llama-3.2-3b/kfold_cv.csv" \
    -- uv run python scripts/probe_robustness.py --device cuda

# ─── 10. Calibration + probe latency ─────────────────────────────────────────

section "Calibration + probe latency (per model)"

calib() {
  local key="$1"; local layer="$2"; local short="$3"
  local out="results/phase2/benchmark/${short}/benchmark.json"
  run "Calibration analysis for ${key}" "$out" -- \
      uv run python scripts/benchmark_probe.py \
        --h5 "data/hidden_states/${key}/bfcl_v4.h5" \
        --layer "$layer" \
        --output "results/phase2/benchmark/${short}"
}

calib llama-3.2-3b      26 llama
calib qwen2.5-3b-native 24 qwen

# ─── 11. End-to-end latency benchmark ────────────────────────────────────────

section "End-to-end latency (probe vs generation, real BFCL prompts)"

latency() {
  local key="$1"; local hf="$2"; local layer="$3"; local fmt="$4"
  local outdir="results/phase2/benchmark/pipeline${5}"
  local out="${outdir}/full_pipeline_latency.json"
  run "Latency benchmark for ${key}" "$out" -- \
      uv run python scripts/benchmark_pipeline.py \
        --model "$hf" \
        --h5 "data/hidden_states/${key}/bfcl_v4.h5" \
        --template "$fmt" --output "$outdir" \
        --bfcl-buckets --output-token-axis 32 128 256 512
}

latency llama-3.2-3b      "meta-llama/Llama-3.2-3B-Instruct" 26 sysprompt ""
latency qwen2.5-3b-native "Qwen/Qwen2.5-3B-Instruct"        24 native    "_qwen"

# ─── 12. Learning curve ──────────────────────────────────────────────────────

section "Learning curve (F1 vs train_size)"

lc() {
  local key="$1"; local layer="$2"
  local out="results/phase2/learning_curve/${key}.csv"
  run "Learning curve for ${key}" "$out" -- \
      uv run python scripts/learning_curve.py \
        --h5 "data/hidden_states/${key}/bfcl_v4.h5" \
        --layer "$layer" --output "$out"
}

lc llama-3.2-3b 26
lc qwen2.5-3b-native 24

# ─── 13. Cross-model transfer (3-way) ────────────────────────────────────────

section "Cross-model transfer (3-way: Llama, Qwen-3B, Phi)"
run "3-way cross-model transfer (Ridge, CKA, direction r, CCA)" \
    "results/phase1/cross_model/transfer_results.csv" \
    -- uv run python scripts/cross_model_transfer.py \
       --device cuda --output-dir results/phase1/cross_model

# ─── 14. Cross-model transfer (5-way) ────────────────────────────────────────

section "Cross-model transfer (5-way + CCA, ~4.5 h on RTX 5080)"
warn "This step takes ~4.5 hours. Skip with N if you don't need 7B numbers."
run "5-way cross-model transfer + CCA dimensionality ablation" \
    "results/phase2/cross_model_5way/transfer_results.csv" \
    -- uv run python scripts/cross_model_transfer.py \
       --device cuda \
       --output-dir results/phase2/cross_model_5way \
       --models llama qwen phi qwen-7b mistral-7b

# ─── 15. Cross-scale ─────────────────────────────────────────────────────────

section "Cross-scale Qwen 3B ↔ 7B"
run "Cross-scale transfer (Qwen 3B ↔ 7B)" \
    "results/phase2/cross_scale/transfer_results.csv" \
    -- uv run python scripts/cross_scale_transfer.py \
       --h5-3b data/hidden_states/qwen2.5-3b-native/bfcl_v4.h5 \
       --layer-3b 24 \
       --h5-7b data/hidden_states/qwen2.5-7b-native/bfcl_v4.h5 \
       --layer-7b 22 \
       --output results/phase2/cross_scale

# ─── 16. Activation patching ─────────────────────────────────────────────────

section "Activation patching (causal direction test, ~30 min per model)"

patch() {
  local key="$1"
  local out="results/phase3/activation_patching/${key}/steering.csv"
  run "Activation patching (steering + random control) for ${key}" "$out" -- \
      uv run python scripts/activation_patching.py \
        --model-key "$key" \
        --random-baseline \
        --n-random-dirs 3 \
        --n-polarity-samples 100
}

patch llama-3.2-3b
patch qwen2.5-3b-native

# ─── 17. Long-prompt OOD ─────────────────────────────────────────────────────

section "Long-prompt OOD (K-turn padding ablation)"

long_prompt() {
  local key="$1"; local k="$2"
  local out="results/phase2/long_prompt_ood/${key}_k${k}/metrics.json"
  run "Long-prompt OOD ${key} K=${k}" "$out" -- \
      uv run python scripts/long_prompt_ood.py \
        --model-key "$key" --k "$k"
}

for k in 0 2 4 8; do
  long_prompt llama-3.2-3b "$k"
  long_prompt qwen2.5-3b-native "$k"
done

# ─── 18. [Exploratory] Probe on When2Call ────────────────────────────────────
# Near-distribution sanity check; results land in results/exploratory/.
# See results/exploratory/README.md for caveats. Not part of headline.

section "[Exploratory] Probe on NVIDIA When2Call (near-distribution; non-headline)"

ood_probe() {
  local key="$1"; local layer="$2"; local short="$3"
  local out="results/exploratory/ood/when2call_${short}/ood_results.json"
  run "Exploratory: probe on When2Call for ${key}" "$out" -- \
      uv run python scripts/eval_ood.py \
        --benchmark when2call \
        --model-key "$key" \
        --layer "$layer" \
        --h5-train "data/hidden_states/${key}/bfcl_v4.h5" \
        --output "results/exploratory/ood/when2call_${short}"
}

ood_probe llama-3.2-3b      26 llama
ood_probe qwen2.5-3b-native 24 qwen

# ════════════════════════════════════════════════════════════════════════════
# LoRA fine-tune pipeline (Steps 19-25) — for §7 (probe vs FT). Slow: ~1-2h
# LoRA training per model. Skip with --skip-lora.
# ════════════════════════════════════════════════════════════════════════════

if [[ $SKIP_LORA -eq 1 ]]; then
  section "LoRA fine-tune pipeline (Steps 19-25) — SKIPPED (--skip-lora)"
  step_no=$((step_no + 7))  # advance counter past skipped steps
else

  # ─── 19. Prepare per-seed FT data ──────────────────────────────────────────

  section "Prepare LoRA training data (BFCL train + Glaive negatives)"
  run "Prepare seed=42 FT data (data/finetune/seed42/)" \
      "data/finetune/seed42/meta.json" \
      -- uv run python scripts/prepare_finetune_data.py \
         --splits data/splits/bfcl_v4_splits.npz \
         --seed 42 \
         --glaive-negatives 10000 \
         --output data/finetune/seed42

  # ─── 20-21. LoRA fine-tune ─────────────────────────────────────────────────

  section "LoRA fine-tune Llama-3.2-3B (~1.5 h on RTX 5080)"
  run "LoRA fine-tune Llama (BFCL+Glaive)" \
      "models/llama-3.2-3b-lora/adapter/adapter_config.json" \
      -- uv run python scripts/finetune_lora.py \
         --model meta-llama/Llama-3.2-3B-Instruct \
         --data-dir data/finetune/seed42 \
         --format sysprompt \
         --output models/llama-3.2-3b-lora

  section "LoRA fine-tune Qwen2.5-3B (~1.5 h on RTX 5080)"
  run "LoRA fine-tune Qwen (BFCL+Glaive)" \
      "models/qwen2.5-3b-lora/adapter/adapter_config.json" \
      -- uv run python scripts/finetune_lora.py \
         --model Qwen/Qwen2.5-3B-Instruct \
         --data-dir data/finetune/seed42 \
         --format native \
         --output models/qwen2.5-3b-lora

  # ─── 22. Evaluate LoRA on BFCL test ────────────────────────────────────────

  section "Evaluate LoRA on BFCL same-test split (n=522)"

  eval_ft() {
    local key="$1"; local hf="$2"; local fmt="$3"; local out_short="$4"
    local out="results/phase2/finetune/${out_short}/results.json"
    run "Evaluate LoRA-${key} on BFCL test" "$out" -- \
        uv run python scripts/eval_finetune.py \
          --model "$hf" \
          --adapter "models/${key}-lora/adapter" \
          --data-dir data/finetune/seed42 \
          --format "$fmt" \
          --output "results/phase2/finetune/${out_short}"
  }

  eval_ft llama-3.2-3b      "meta-llama/Llama-3.2-3B-Instruct" sysprompt llama-3.2-3b
  eval_ft qwen2.5-3b-native "Qwen/Qwen2.5-3B-Instruct"        native    qwen2.5-3b

  # ─── 23. [Exploratory] Evaluate LoRA on When2Call ──────────────────────────
  # Near-distribution sanity check; results land in results/exploratory/.
  # See results/exploratory/README.md for caveats. Not part of headline.

  section "[Exploratory] LoRA on NVIDIA When2Call (near-distribution; non-headline)"

  eval_ft_ood() {
    local key="$1"; local hf="$2"; local fmt="$3"; local short="$4"
    local out="results/exploratory/ft_ood/${short}/ft_ood_results.json"
    run "Exploratory: LoRA-${key} on When2Call" "$out" -- \
        uv run python scripts/eval_finetune_ood.py \
          --model "$hf" \
          --adapter "models/${key}-lora/adapter" \
          --format "$fmt" \
          --output "results/exploratory/ft_ood/${short}"
  }

  eval_ft_ood llama-3.2-3b      "meta-llama/Llama-3.2-3B-Instruct" sysprompt llama-3.2-3b
  eval_ft_ood qwen2.5-3b-native "Qwen/Qwen2.5-3B-Instruct"        native    qwen2.5-3b

  # ─── 24. Probe on same test as LoRA ────────────────────────────────────────

  section "Probe on same test split as LoRA (head-to-head, §7)"

  probe_same() {
    local key="$1"; local layer="$2"
    local out="results/phase2/probe_same_test/${key}/results.json"
    run "Probe same-test for ${key}" "$out" -- \
        uv run python scripts/eval_probe_same_test.py \
          --model-key "$key" --layer "$layer" \
          --output "results/phase2/probe_same_test/${key}"
  }

  probe_same llama-3.2-3b      26
  probe_same qwen2.5-3b-native 24
fi

# ─── 25. Tests ───────────────────────────────────────────────────────────────

section "Run test suite"
if ask "Run pytest?"; then
  if [[ $DRY_RUN -eq 0 ]]; then
    uv run pytest -q
  else
    note "$ uv run pytest -q"
  fi
fi

# ─── 26. Notebook ────────────────────────────────────────────────────────────

section "Open results notebook"
if ask "Launch notebooks/results.ipynb in Jupyter?"; then
  if [[ $DRY_RUN -eq 0 ]]; then
    uv run jupyter notebook notebooks/results.ipynb
  else
    note "$ uv run jupyter notebook notebooks/results.ipynb"
  fi
fi

echo
ok "${BOLD}All steps walked through. See docs/results.md for canonical numbers.${RESET}"
