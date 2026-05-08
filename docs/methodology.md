# Methodology

This document describes the experimental design, recipes, and statistical
methods used in the project. For the headline numbers, see
[results.md](results.md). For the public summary, see the
[README](../README.md).

## 1. Research question

Can the question *"should this prompt invoke a tool?"* be answered from a
language model's hidden states *before* autoregressive generation begins?

If yes, this enables:
- **Fast routing** — gate the LLM call on a hidden-state classifier instead
  of waiting for full decode.
- **Template-robust gating** — generation accuracy on tool-use is fragile
  to chat-template variation (we observed 21pp swings); a probe operating
  on internal states should be more stable.
- **Cross-model deployment** — a probe trained on one model's hidden states
  may transfer to others if the tool-use direction is universal.

The novel contributions vs prior work (Healy et al. 2026 do *post-hoc*
hallucination detection after tool-call generation; PING does
factuality/calibration for QA, not tool calling): this work probes
*pre-generation* and adds a template-invariance experiment that, to our
knowledge, has no prior analogue.

## 2. Hardware & software stack

- GPU: NVIDIA GeForce RTX 5080 (Blackwell sm_120), 16 GB VRAM
- Precision: `bfloat16` for model inference, `float16` for HDF5 storage
- Software: PyTorch 2.11.0+cu130, Python 3.11
- Environment manager: `uv` (see [pyproject.toml](../pyproject.toml))
- Key libraries: `transformers ≥4.46`, `accelerate`, `bitsandbytes`,
  `scikit-learn`, `h5py`, `rich`

Note on Blackwell: standard PyTorch wheels do not yet support sm_120.
A cu128+ build is required.

## 3. Models

Five models across three architecture families and two scales:

| Model | Params | Layers | Hidden dim | Tool format |
|---|---|---|---|---|
| Llama-3.2-3B-Instruct | 3.2B | 28 | 3072 | system prompt |
| Qwen2.5-3B-Instruct (native) | 3.1B | 36 | 2048 | native `tools=` |
| Qwen2.5-3B-Instruct (sysprompt) | 3.1B | 36 | 2048 | system prompt |
| Phi-3.5-mini-Instruct | 3.8B | 32 | 3072 | system prompt |
| Qwen2.5-7B-Instruct | 7.6B | 28 | 3584 | native `tools=` |
| Mistral-7B-Instruct-v0.3 | 7.2B | 32 | 4096 | system prompt |

The two Qwen-3B variants intentionally differ only in tool format. Using a
system prompt instead of the native `tools=` parameter causes pervasive
`{{...}}` Jinja-template artifacts in nearly all generations, but raises
irrelevance refusal rate by 21pp (84.6% vs 63.3%). This template effect is
the basis of the cross-template invariance experiment.

The model registry lives in
[scripts/collect_hidden_states.py](../scripts/collect_hidden_states.py)
and [scripts/cross_model_transfer.py](../scripts/cross_model_transfer.py)
under `MODEL_CONFIGS`.

## 4. Datasets

### 4.1 BFCL v4 (probe training and evaluation)

[Berkeley Function Calling Leaderboard v4](https://gorilla.cs.berkeley.edu/leaderboard.html):
3,475 samples across 10 categories, 2,351 tool-needed (positive) / 1,124
no-tool (negative). Class ratio 67.7% / 32.3%.

| Category | Samples | Label |
|---|---|---|
| simple_python | 400 | tool_needed |
| multiple | 200 | tool_needed |
| parallel | 200 | tool_needed |
| parallel_multiple | 200 | tool_needed |
| live_simple | 258 | tool_needed |
| live_multiple | 1,053 | tool_needed |
| live_parallel | 16 | tool_needed |
| live_parallel_multiple | 24 | tool_needed |
| irrelevance | 240 | no_tool |
| live_irrelevance | 884 | no_tool |

Live vs non-live matters: non-live categories are nearly trivially
classified (~100% probe accuracy); the live categories carry the real
signal (85–97% accuracy). Reported headline numbers always include live.

### 4.2 xLAM + Glaive (LoRA fine-tune comparison only)

The probe-vs-fine-tune comparison uses an 80k mixed pool:

- xLAM-60k (Salesforce) — 60,000 positive examples (tool calls)
- Glaive v2 (no-tool subset) — ~15,000 hard negatives (tools available
  but no tool needed)
- Glaive v2 (no-tools-at-all) — ~5,000 easy negatives
- Class ratio 75% positive / 25% negative
- Prepared by [scripts/prepare_mixed_dataset.py](../scripts/prepare_mixed_dataset.py)

**Probes never touch this 80k pool.** Probes train only on the 70% train
slice of the 3,475 BFCL samples (~2,431 examples). The fine-tune
comparison demonstrates that the +Glaive data — *not* the LoRA
architecture — is what gives FT its edge over the probe on irrelevance.

### 4.3 Splits

Three split strategies live in [src/data/splits.py](../src/data/splits.py):

- **Stratified split** (default): 70% train / 15% val / 15% test,
  stratified by (category, label). The standard reporting split.
- **Group split** (`group_split`): groups defined by canonical
  tool-schema signature hash. Eliminates schema leakage — 59% of standard
  split's test functions appear in train. Group-split numbers are the
  honest "deployed on unseen schemas" floor.
- **k-fold CV** (5 folds): used for headline `f1_macro ± std` numbers.
  Std typically lands at 0.005–0.013.

Sample IDs are sorted in the HDF5 *before* splitting so that re-extraction
on a different filesystem reproduces the same splits exactly. The split
helper accepts a `--remap-from` mode (in
[scripts/save_splits.py](../scripts/save_splits.py)) that re-derives row
indices from a previous-run's sample-id sets, so re-extracted hidden
states do not require LoRA retraining.

## 5. Hidden-state extraction

Pipeline in [scripts/collect_hidden_states.py](../scripts/collect_hidden_states.py):

1. Format each BFCL sample with the model's chat template.
2. Forward pass with `output_hidden_states=True`.
3. Skip the embedding layer — `outputs.hidden_states[1:]` (so what we
   call "layer 0" is the *first transformer block output*, not raw
   embeddings).
4. Save per-layer hidden states at three pooling positions: `hidden_last`
   (last prompt token), `hidden_mean` (mean over prompt tokens),
   `hidden_assistant` (last token before assistant generation).

Two recipe details that materially affect the probe:

- **Left-truncation** (`tokenizer.truncation_side = "left"`). The
  HuggingFace default is right-truncation, which silently moves the
  last-token hidden state inside the system-prompt JSON when prompts
  exceed `max_length`. For Phi-3.5-mini at 2048-token cap, this affected
  ~7.5% of single-turn samples; for Llama on multi-turn 8192-cap it hit
  16% of samples. Left-truncation keeps the assistant generation prefix
  pinned at the last position.
- **`add_special_tokens=False` on tokenization.** Chat templates already
  emit the model's BOS (e.g. `<|begin_of_text|>` for Llama 3); the
  tokenizer's default would prepend a second BOS, shifting every
  position by one and inflating `prompt_len`.

HDF5 schema (per model):

```
hidden_last       [N, num_layers, hidden_dim]  float16
hidden_mean       [N, num_layers, hidden_dim]  float16
hidden_assistant  [N, num_layers, hidden_dim]  float16
sample_ids        [N]                          string
categories        [N]                          string
label_irrelevance [N]                          int8 (1=tool_needed, 0=no_tool)
tools_count       [N]                          int16
prompt_len        [N]                          int32
attrs: model_key, hf_id, template, num_layers, hidden_dim, num_samples
```

Storage: ~1.5–1.8 GB per model. Extraction time on RTX 5080: ~3.5 min for
3,475 samples.

## 6. Probe architectures

Three architectures live in [src/models/probes.py](../src/models/probes.py):

- `LinearProbe(input_dim, num_labels)` — `nn.Linear`. Default; all
  headline numbers use this.
- `MLPProbe(input_dim, num_labels, hidden_dim=256, dropout=0.1)` — 2-layer
  MLP with GELU activation in the experiment scripts (NB: the
  general-purpose `src/models/probes.py:MLPProbe` uses ReLU, but headline
  numbers come from `compare_architectures.py` which uses GELU).
- `AttentionProbe` — attention-weighted pooling + MLP. Only used in
  ablations.

Parameter counts (binary classification, single-layer):

| Model | Linear | MLP (hidden=256) | Multi-layer concat (3) |
|---|---|---|---|
| Llama-3.2-3B (3072) | 3,073 | 786,945 (256×) | 9,217 |
| Qwen2.5-3B (2048) | 2,049 | 524,801 (256×) | 6,145 |

### 6.1 Training recipe

Used by all Phase 1 / Phase 2 result scripts (`sweep_layers.py`,
`compare_architectures.py`, `probe_robustness.py`,
`cross_model_transfer.py`):

```yaml
optimizer:           AdamW
lr:                  3e-3
weight_decay:        0.01
lr_schedule:         CosineAnnealingLR (T_max=epochs)
loss:                BCEWithLogitsLoss(pos_weight = n_neg / n_pos)
batch_size:          64
max_epochs:          50
early_stopping:      patience=5 on val_f1 (NOT val_loss)
```

Class-balanced loss is critical given 67.7% / 32.3% imbalance — naive BCE
biases hard toward predicting "tool_needed" everywhere. The legacy
`src/training/trainer.py` uses different defaults (lr=1e-3, no scheduler,
unweighted BCE, early stop on val_loss); it is **not** used for headline
numbers.

### 6.2 Pooling

Last-token pooling (`hidden_last`) is used everywhere. It beats mean
pooling by 7–11pp absolute (model-dependent) — the tool-use decision is
concentrated at the generation boundary.

### 6.3 Layer choice

All headline numbers use a hard-coded layer per model: Llama L26, Qwen
L24, set in [scripts/probe_robustness.py](../scripts/probe_robustness.py)
under `DEFAULT_MODELS`. The layer-sweep CSVs in
`results/phase1/<model>/layer_sweep.csv` record only test-set metrics,
so the sweep itself functions as a layer-search aid rather than a
val-optimal selector. Re-running the sweep with val-F1 tracking is
on the to-do list before any "val-optimal layer" claim is made
externally; until then, treat the figure as illustrative and the
hard-coded layers as the canonical choice.

## 7. Statistical methodology

### 7.1 Bootstrap confidence intervals

For paired comparisons (e.g. linear vs MLP), we compute the centered
*Achieved Significance Level* (Efron–Tibshirani §16):

1. Compute observed Δ = mean(metric_A) − mean(metric_B) on test.
2. Resample test indices with replacement; recompute Δ* on the resample.
3. Center: subtract observed Δ from each Δ* to get the null distribution.
4. p_centered_asl = fraction of |Δ* − Δ| ≥ |Δ|.

This replaces the percentile-method p-value (which over-rejects on
degenerate ties) and is reported alongside the percentile p for backward
comparison. The bootstrap is *paired* on test sample indices to remove
sample-level noise.

### 7.2 Selectivity (Hewitt & Liang 2019)

Selectivity = real_F1 − shuffled_F1. Higher selectivity means the probe
is fitting genuine structure, not noise the architecture's expressive
power can absorb.

Layer choice for selectivity uses leave-one-seed-out (LOSO) cross-validated
selection: for each held-out test seed *s*, the val-optimal layer is
picked from val-F1 of seeds *s' ≠ s*. Test selectivity for seed *s* is
computed at that layer; the headline is the mean across held-out seeds.
Without LOSO, the same seeds' val splits inform both layer choice AND the
test-selectivity CI — a subtle leak.

### 7.3 Wilson 95% CIs for proportions

All flip-rate / suppression-rate / refusal-rate CIs use the Wilson score
interval, not normal approximation, because event counts can be small
(`wilson_ci(k, n)` in
[scripts/activation_patching.py](../scripts/activation_patching.py)).
Validated by [tests/test_wilson_ci.py](../tests/test_wilson_ci.py).

### 7.4 Threshold selection

Two threshold reports per probe:

- **Test-grid sensitivity** (analysis): F1 at threshold t ∈ {0.3, 0.4,
  0.5, 0.6, 0.7}, dumped to CSV. Useful for understanding the curve but
  *not* a deployment number.
- **Val-optimal threshold** (deployment-equivalent): for each seed, pick
  t* that maximizes F1 on val; report F1 on test at t*. The headline
  deployment-equivalent number.

## 8. Cross-model representation analysis

Implemented in
[scripts/cross_model_transfer.py](../scripts/cross_model_transfer.py).
Five tests probe the *same* "tool-use direction" claim from different
angles.

**Same-tokenizer caveat.** Qwen-3B and Qwen-7B share a tokenizer. For
this pair, the alignment set consists of token-identical prompts —
only post-embedding hidden states differ — which is a strictly easier
problem than aligning across different tokenizations. The Qwen ↔ Qwen-7B
results (CKA 0.81, retention 99.2%/98.1%) are the easiest case and
should be reported separately from the cross-architecture pairs. The
load-bearing universality claim rests on the 18 cross-architecture
pairs (mean retention 98.76%, min 96.49%), not the same-family pair.

### 8.1 Centered Kernel Alignment (CKA)

Linear CKA on layer-best hidden states across model pairs. CKA ∈ [0, 1];
values >0.5 indicate substantial representation similarity. Llama,
Qwen-3B, and Phi land at 0.49–0.58 pairwise; the Qwen-3B↔Qwen-7B pair
hits 0.81 (same family).

### 8.2 Ridge alignment with leakage-free α

For pair `A → B`, fit a Ridge regression mapping hidden_A → hidden_B on
held-out alignment samples, then train a probe on `Ridge(hidden_A_train)`
and evaluate on `Ridge(hidden_B_test)`. Retention = transferred F1 ÷
target's in-model F1.

The Ridge α is selected with no leakage between alignment and
probe-training: `align_idx` is split 80/20, α swept on the 80%, model
refit on the full `align_idx` with the best α. The `align_idx`,
`probe_train_idx`, and `test_idx` are mutually disjoint. 3 seeds,
3,475-sample alignment set for the 5-way matrix.

**Retention is uncalibrated.** Retention is computed as
`transferred_F1 / target_in_model_F1`, but no random-orthogonal-map
control bounds what retention is achievable from noise alone. 5/20
pairs show retention >100% in the 5-way matrix (max 101.30%
qwen→mistral-7b, 4 of 5 with target = mistral-7b which has the lowest
in-model F1). The alignment-free probe-direction correlation in §8.4
(Pearson r = 0.89–0.93) does not depend on Ridge and is the cleaner
load-bearing signal for representation universality.

### 8.3 CCA dimensionality ablation

Sklearn `CCA(n_components=d_cca)` with d_cca ∈ {4, 8, 16, 32, 64, 128}
across all pairs and 3 seeds. Each fit is followed by a probe trained on
the source's CCA projection and evaluated on the target's CCA projection.

CCA on `n_train (~2433) < hidden_dim (3072–4096)` is in the rank-deficient
regime and NIPALS occasionally fails to converge for d_cca ≥ 64
(`np.linalg.LinAlgError`); failures are logged and that seed contributes
zero to the mean. Retention is substantially lower than Ridge (0.55–0.69
at d=128 vs 0.91+ for Ridge), suggesting the tool-use signal is
distributed across many dimensions in a way CCA's orthogonal constraint
doesn't fully capture. Ridge alignment carries the load; CCA is auxiliary
evidence.

A 5-way × 6 d_cca × 3 seeds run takes ~4.5 hours wall on RTX 5080.

### 8.4 Probe-direction correlation

For each pair, compute Pearson r between projections of test points onto
each model's separately-trained probe direction. r > 0.89 across all
pairs (p ≪ 1e-50), strengthening the claim that the per-model probes are
discovering the *same* direction up to a basis change.

## 9. Activation patching

Implemented in
[scripts/activation_patching.py](../scripts/activation_patching.py). Tests
whether the probe direction is *causally* responsible for tool-call
behavior, not just *correlated* with it.

### 9.1 Steering setup

- N = 150 no-tool test samples for the positive-α sweep (flip rate =
  message → tool).
- N = 100 tool-needed test samples for the negative-α polarity check
  (suppression rate = tool → message).
- Probe direction `w` taken from the cached probe at the model's best
  layer; unit-normalized `w_unit = w / ||w||`.
- Forward hook on `model.model.layers[L]` adds `α · w_unit` to the **last
  token position** of the layer output, on the **prefill pass only**
  (closure-flag flips after the first call).
- Greedy decoding (`do_sample=False`), `max_new_tokens=64`.
- α grid: positive {0, 1, 3, 5, 10, 20}, negative {0, −3, −5, −10, −20}.

Two output classifiers per generation: a lenient regex (catches
"use/call/invoke + function name") and a strict JSON-only matcher
(`classify_strict`). The strict classifier is the headline metric.

### 9.2 Random-direction control

To gate the *direction-specific* causal claim against random-perturbation
confounds:

> H₀: at α=20, *any* large unit-norm perturbation at the probe layer
> flips tool-call rate.<br/>
> H₁: only the probe direction (or directions strongly correlated with
> it) does.

We sweep K random unit-vector directions at the same α grid and same N
(K=10 for Llama, seeds 1000–1009; K=3 for Qwen, seeds 1000–1002).
The probe direction must beat *every* random direction (per-seed, not
just on average) AND its Wilson CI should not overlap the random-max
Wilson CI for H₀ to be rejected with statistical separation. At α=20
(strict classifier):

- **Llama L26:** probe 6.7% [3.7, 11.8] vs random per-seed max 2.7%
  [1.0, 6.7] — ~2.5× over the worst random direction, ~3.8× over the
  mean. **Wilson CIs overlap by ~3 pp.** The probe beats every
  individual random seed (per-seed flip rates 0.7%–2.7%, all below the
  probe's 6.7%), so the *direction-is-special* qualitative ordering
  holds, but the per-sample uncertainty at n=150 is too large to
  declare statistical separation against the strongest possible random
  direction. Read this as suggestive, not conclusive: a follow-up at
  n≥500 or α>20 would be needed.
- **Qwen L24:** probe 12.7% [8.3, 18.9] vs random per-seed max 2.7%
  [1.0, 6.7] — ~4.7× over the worst, ~11.5× over the mean. **CIs do
  not overlap** (gap ≈ 1.6 pp). H₀ is rejected for Qwen with the
  caveat that K=3 is a small random sample.

### 9.3 Polarity asymmetry

At n=100 polarity samples, Qwen shows real but modest negative-α
suppression (6.0% [2.8, 12.5] at α=−20); Llama is at the noise floor
(2.0% [0.6, 7.0]). The asymmetry between positive-α steering (12.7%)
and negative-α suppression (6.0%) for Qwen is *suggestive* of
tool-needed samples having a stronger natural representation than
no-tool samples — but at n=100 with a 6% effect, the interpretation is
one effect-size measurement away from noise. Cite as a hypothesis to
follow up, not an established asymmetry.

## 10. Length-robustness ablation

Tests deployability under prompt-length expansion. **This is not OOD.**
Filler turns are sampled from `splits["train_42"]`, on which the probe
was trained — so the probe has seen the filler content. The experiment
isolates *prompt-length sensitivity* from content distribution shift.

For each test sample (n=522, seed=42 BFCL test), prepend K user/assistant
turn pairs drawn at random from the BFCL train pool. Prepended assistant
responses are short canned acknowledgments. The TARGET user turn is the
original test sample's question; tools and label are unchanged. K ∈
{0, 2, 4, 8}. Implemented in
[scripts/long_prompt_ood.py](../scripts/long_prompt_ood.py) (the script
name is historical; the experiment is length-robustness).

## 11. Reproducibility

Determinism contract:
- `set_deterministic_seed(42)` at the top of every script seeds Python,
  NumPy, PyTorch (CPU+CUDA), and sets `torch.use_deterministic_algorithms(True)`.
- `seed_from(*args)` in [src/training/determinism.py](../src/training/determinism.py)
  is an md5-based hash of stringified arguments. It is used to derive
  per-experiment seeds (e.g. `seed_from("cca_abl", seed, a, b, d_cca)`) and
  is stable across processes regardless of `PYTHONHASHSEED`.
- For exact reproduction of seed-derived experiment IDs:
  `PYTHONHASHSEED=0 uv run python scripts/...`. See
  [reproduction.md](reproduction.md) for the deepdive.

Caveats:
- PyTorch deterministic mode does not eliminate cross-driver / cross-CUDA
  flutter on small test sets (n=696 per fold). Across compatible drivers
  the std typically lands at 0.005–0.013 on F1_macro; identical-driver
  re-runs match to ≤1e-4.
- BF16 inference is non-associative; small numerical drift in hidden
  states is expected across hardware generations.
- Sample-id-sorted HDF5 is the canonical extraction order; re-extractions
  on a different filesystem will reproduce identical splits via
  [scripts/save_splits.py](../scripts/save_splits.py)`--remap-from`.
