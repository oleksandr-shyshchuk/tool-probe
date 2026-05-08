# Reproduction guide

This document covers the practical details of reproducing the numbers in
[results.md](results.md). For interactive step-by-step execution use the
top-level `run.sh`. For experimental design see
[methodology.md](methodology.md).

## Hardware requirements

- GPU with ≥ 16 GB VRAM (Llama-3.2-3B and Qwen-3B fit; Mistral-7B and
  Qwen-7B require `--cpu-offload` on 16 GB cards, ~9 min extraction
  on RTX 5080).
- ~100 GB disk total: 60 GB for HuggingFace model caches, ~10 GB for
  hidden-state HDF5 files across all models, ~5 GB for processed data.
- CPU: hidden-state extraction is GPU-bound; probe training and
  cross-model analysis are CPU-bound (sklearn). 8+ cores recommended;
  CCA dimensionality ablation on 5 models takes ~4.5 h on 8 BLAS threads.

The original work was done on an NVIDIA RTX 5080 (Blackwell sm_120),
16 GB VRAM. **Standard PyTorch wheels do not yet support sm_120** — a
cu128+ build is required. Verify with:

```bash
uv run python -c "import torch; print(torch.randn(8,8,device='cuda')@torch.randn(8,8,device='cuda').T)"
```

If you see a CUDA error mentioning compute capability, install the
nightly cu128 wheel from `https://download.pytorch.org/whl/nightly/cu128`.

## Environment setup

```bash
# Install uv if not already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create venv and install dependencies
uv sync --extra dev

# Copy and fill the env file
cp .env.example .env
# Required:  HF_TOKEN  (for gated Llama / Mistral)
# Optional:  WANDB_API_KEY, OPENAI_API_KEY

# Verify GPU + torch
uv run python scripts/smoke_test.py
```

Python 3.11 is pinned via `.python-version`. The lockfile (`uv.lock`)
records exact dependency versions used in the published numbers; running
`uv sync` will install the lockfile-pinned versions.

## Determinism contract

```bash
export PYTHONHASHSEED=0
# Or per-command:
PYTHONHASHSEED=0 uv run python scripts/probe_robustness.py --device cuda
```

`set_deterministic_seed(42)` at the top of every script seeds Python,
NumPy, PyTorch (CPU+CUDA), and turns on
`torch.use_deterministic_algorithms(True)`. `seed_from(*args)` is an
md5-based hash used to derive per-experiment seeds. It is stable across
processes regardless of `PYTHONHASHSEED` for already-stringified inputs,
but `PYTHONHASHSEED=0` fixes hash randomization for any subprocesses that
hash dict keys etc.

**Caveats:**

- PyTorch deterministic mode does not eliminate cross-driver /
  cross-CUDA flutter on small test sets (n = 696 per fold). Across
  compatible drivers the std typically lands at 0.005–0.013 on
  `f1_macro`; identical-driver re-runs match to ≤ 1e-4.
- BF16 inference is non-associative; small numerical drift in hidden
  states is expected across hardware generations.
- Sample-id-sorted HDF5 is the canonical extraction order.
  Re-extractions on a different filesystem will reproduce identical
  splits via `scripts/save_splits.py --remap-from <old.npz>` (reads the
  old per-split sample-id sets and re-derives row indices for the new
  sorted H5; sample-id content of every split is preserved).

## Data download

```bash
uv run python scripts/download_data.py
```

This pulls:

- **BFCL v4** (Berkeley Function Calling Leaderboard) — primary
  benchmark, ~3,475 samples. Cloned from
  `https://github.com/ShishirPatil/gorilla.git` with `--depth 1` from
  upstream `master`. **There is no commit pin** — re-running on a
  different day may pull different upstream content. For exact
  reproduction of the numbers in [results.md](results.md), record the
  upstream commit from your local clone
  (`git -C data/raw/gorilla rev-parse HEAD`) and pin to it before
  re-extracting hidden states.
- **xLAM-60k** (Salesforce) — positive examples for the LoRA
  fine-tune comparison.
- **Glaive v2** — negative examples (no-tool subset + no-tools subset)
  for the LoRA fine-tune comparison.

Total download is ~2 GB.

## Step-by-step pipeline

The full reproduction pipeline (mirror of `run.sh`):

```bash
# 1. Hidden-state extraction (one per model, ~3.5–9 min per model)
uv run python scripts/collect_hidden_states.py \
    --model-key llama-3.2-3b \
    --output data/hidden_states/llama-3.2-3b/bfcl_v4.h5

# 2. Save canonical splits (deterministic from sample-ids)
uv run python scripts/save_splits.py

# 3. Layer sweep (one per model, ~10 min)
uv run python scripts/sweep_layers.py \
    --h5 data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \
    --output results/phase1/llama-3.2-3b/layer_sweep.csv

# 4. Architecture comparison (one per model, ~30 min)
uv run python scripts/compare_architectures.py \
    --h5 data/hidden_states/llama-3.2-3b/bfcl_v4.h5 \
    --layers 15 22 26 \
    --output results/phase1/llama-3.2-3b/arch_comparison.csv

# 5. Probe robustness (k-fold, group-split, cross-template, ~20 min)
uv run python scripts/probe_robustness.py --device cuda

# 6. Cross-model transfer (3-way, ~15 min)
uv run python scripts/cross_model_transfer.py --device cuda \
    --output-dir results/phase1/cross_model

# 7. Cross-model 5-way + CCA (~4.5 h)
uv run python scripts/cross_model_transfer.py --device cuda \
    --output-dir results/phase2/cross_model_5way \
    --models llama qwen phi qwen-7b mistral-7b

# 8. Activation patching (one per model, ~30 min)
uv run python scripts/activation_patching.py \
    --model-key llama-3.2-3b \
    --random-baseline \
    --n-random-dirs 3 \
    --n-polarity-samples 100

# 9. Length-robustness ablation (one per model × K, ~5 min each)
uv run python scripts/long_prompt_ood.py \
    --model-key llama-3.2-3b --k 4
```

For a fully scripted reproduction with y/n prompts at each stage, see
`run.sh` at the repo root.

## Tests

```bash
uv run pytest                                  # all tests
uv run pytest tests/test_wilson_ci.py          # Wilson CI smoke test
uv run pytest tests/test_determinism.py        # seed_from contract
uv run pytest tests/test_splits.py             # split helpers
uv run pytest tests/test_classify_response.py  # output classifier regressions
uv run pytest tests/test_probe_reproducibility.py  # cached-probe F1 floor
```

The probe-reproducibility tests require cached H5 files and probe
weights. They are skipped if the artifacts are missing (CI on a fresh
checkout will skip them; local dev with extracted hidden states will run
them). The threshold (≥ 0.85 macro F1) catches catastrophic regressions
without pinning a specific paper number — exact numbers live in
`results/phase1/robustness/<model>/kfold_cv.csv`.

## Common gotchas

- **`PYTHONHASHSEED` not set.** `seed_from()` is md5-based so its outputs
  don't depend on `PYTHONHASHSEED`, but per-process determinism for any
  intermediate dict-hashing benefits from setting it. Set it once in
  your shell.
- **Right-truncation.** All extraction scripts set
  `tokenizer.truncation_side = "left"`. If you re-implement, do the same
  — right-truncation moves the last-position hidden state inside the
  system-prompt JSON for ~2.5–7.5% of single-turn samples (model and
  cap dependent), making the probe-anchor meaningless on those.
- **Double BOS.** Always tokenize chat-templated prompts with
  `add_special_tokens=False`. The chat template already emits the
  model's BOS token; the tokenizer default would prepend a second one
  and shift every position.
- **CCA convergence on n < d.** Sklearn `CCA` with `n_components ≥ 64`
  on n_train < hidden_dim pairs (e.g. Phi 3072, Qwen-7B 3584,
  Mistral-7B 4096 with n_train ≈ 2,433) occasionally fails to converge
  (`np.linalg.LinAlgError`). Failures are logged and that seed
  contributes zero to the mean. The 5-way CCA ablation expects ~3 SVD
  failures across the 180 fits.
- **GPU ≠ 16 GB.** Mistral-7B and Qwen-7B require `--cpu-offload` on
  16 GB cards. Llama-3B / Qwen-3B / Phi-3.5-mini fit natively in 16 GB.
- **Re-extraction with new sort.** Run
  `scripts/save_splits.py --remap-from <old.npz>` to preserve sample-id
  sets in splits. This avoids LoRA retraining when only the H5 row
  ordering changes.
