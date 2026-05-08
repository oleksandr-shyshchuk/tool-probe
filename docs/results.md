# Results

Canonical numbers across all experiments. Companion to
[methodology.md](methodology.md), which describes how each measurement
is defined and computed.

**Task definition.** The probe predicts a *binary* label
`irrelevance ∈ {0, 1}`: 1 = a tool is needed for this user request, 0 =
no tool is needed (the `irrelevance` and `live_irrelevance` BFCL
categories). It is **not** a tool-selection or argument-generation
predictor. All `f1_macro` / `recall_no_tool` / AUC numbers below are on
this binary task. The probe predicts a necessary condition for a correct
tool call (whether to call at all), not full multi-class tool-call
accuracy. Probe-vs-FT comparisons (§7) classify generation into the
same binary label space so that both methods are evaluated on the same
task.

**Layer choice.** All headline numbers use a hard-coded layer per model
(Llama L26, Qwen L24), set in
[`scripts/probe_robustness.py`](../scripts/probe_robustness.py) under
`DEFAULT_MODELS`. The layer-sweep CSVs in `phase1/<model>/layer_sweep.csv`
record only test-set metrics, so the sweep is presented as a
layer-search aid rather than a "val-optimal" selector. Re-running the
sweep with val-F1 tracking is on the to-do list before any external
"val-optimal" claim.

All numbers regenerated on RTX 5080, deterministic mode,
`PYTHONHASHSEED=0`, sample-id-sorted HDF5, left-truncated extraction with
`add_special_tokens=False`. CSV/JSON sources cited per row.

---

## 1. Probe core performance (binary irrelevance, layer 26 / 24)

**Headline metric: GroupKFold F1_macro** — leakage-free (function-schema
groups disjoint across folds). The standard 5-fold CV with stratified
splits is reported alongside as an upper bound; it allows the same
function schema to appear in both train and test of one fold (≈ +1.4 to
+2.0 pp inflation), so it overstates real-world generalization to unseen
tools. Use the GroupKFold row in any paper-grade citation.

| Metric | Llama-3.2-3B (L26) | Qwen2.5-3B (L24, native) | Source |
|---|---|---|---|
| **GroupKFold F1_macro (canonical)** | **0.8983 ± 0.0259** | **0.9256 ± 0.0249** | `phase1/robustness/{model}/group_kfold_cv.csv` |
| 5-fold CV F1_macro (stratified, upper bound) | 0.9179 ± 0.0086 | 0.9392 ± 0.0048 | `phase1/robustness/{model}/kfold_cv.csv` |
| 5-fold CV recall_no_tool (upper bound) | 0.8826 ± 0.0240 | 0.8995 ± 0.0119 | same |
| Group-split (3 seeds) F1_macro: standard | 0.9218 | 0.9310 | `phase1/robustness/{model}/group_split.csv` |
| Group-split: group | 0.8949 | 0.9158 | same |
| Group-split Δ | −0.0269 | −0.0152 | same |
| Live-only F1_macro: all categories | 0.9125 | 0.9378 | `phase1/robustness/{model}/live_only.csv` |
| Live-only F1_macro: live-only categories | 0.8980 | 0.9256 | same |
| Threshold val-optimal `t*` | 0.533 | 0.483 | `phase1/robustness/{model}/threshold_val_optimal.csv` |
| Test F1 at val-optimal threshold | 0.9200 | 0.9390 | same |
| Probe-vs-generation: probe recall_no_tool (GroupKFold canonical) | 0.8367 ± 0.0640 | 0.8729 ± 0.0513 | derived from group_kfold_cv.csv |
| Probe-vs-generation: gen recall_no_tool (free-sample, full irrelevance pool) | 0.637 | 0.633 | baseline |
| Probe-vs-generation: gen recall_no_tool (same-test n=522 base zero-shot) | 0.367 | 0.568 | `phase2/finetune/{model}-base/results.json` |
| **Δ probe over generation (GroupKFold canonical, vs free-sample)** | **+20.0 pp** | **+24.0 pp** | derived |
| **Δ probe over generation (GroupKFold canonical, vs same-test base)** | **+47.0 pp** | **+30.5 pp** | derived |

Two generation baselines coexist for `recall_no_tool`. The "free-sample"
0.637/0.633 is a Phase-1 baseline (full irrelevance pool, model's own
prompt format). The "same-test" 0.367/0.568 is from `eval_finetune.py`
using the BFCL n=522 test split with the FT-eval prompt format (directly
comparable to the probe and to LoRA-FT). Use the same-test number for
any head-to-head probe vs base-vs-FT claim; use the free-sample number
when the comparison is to the model's "natural" refusal rate. The
qualitative claim (probe ≫ generation on no-tool detection) holds under
either baseline; magnitudes differ by ~25 pp for Llama and ~6 pp for
Qwen — be consistent.

## 2. Architecture comparison (n=9 each, 3 layers × 3 seeds)

| Architecture | Params | Llama mean ± std | Qwen mean ± std |
|---|---|---|---|
| Linear | 3K / 2K | 0.9107 ± 0.0083 | 0.9271 ± 0.0171 |
| MLP (256, GELU) | 787K / 525K | 0.9194 ± 0.0109 | 0.9310 ± 0.0115 |
| Multi-layer concat (3 layers) | 9K / 6K | 0.9191 ± 0.0088 | 0.9345 ± 0.0088 |
| Shuffled control (10 seeds) | 3K / 2K | 0.5031 ± 0.0977 | 0.4974 ± 0.1202 |

Source: `phase1/{model}/arch_comparison.csv`.

**Selectivity (Hewitt & Liang 2019, real − shuffled, LOSO layer choice):**
- Llama: **0.486 ± 0.068** (held-out test seeds at L22/L22/L26)
- Qwen: **0.436 ± 0.078** (held-out test seeds, all at L24)
- Permutation p (real > shuffled, 10000 pooled-permutation resamples):
  Llama **0.0028**, Qwen **0.0022**.

The shuffled-control AUC sits at chance (≈0.49); the macro-F1 lands at
0.50 ± 0.10 because the class-balanced loss (`pos_weight = n_neg / n_pos`)
keeps random-trained probes near a balanced prediction set on the
imbalanced test distribution. Selectivity is computed as
`real_F1 − shuffled_F1`, which is unaffected by this F1 vs majority-class
distinction.

**Linear vs MLP, per-sample paired bootstrap, centered ASL p:**
- Llama: Δ = −0.011 / −0.020 / +0.009 (3 seeds), 2 of 3 CIs exclude
  0, p_centered ∈ {0.028, 0.042, 0.128} → **MLP marginally better,
  mostly significant**.
- Qwen: Δ ≈ 0 (3 seeds), all CIs cover 0, p ≥ 0.16 → **no significant gap**.

The "linear is sufficient" claim is conditional on the model: holds for
Qwen, marginal for Llama (a 256× larger MLP gives a small but
reproducible 1–2 pp bump on Llama at the chosen layer).

## 3. Cross-template invariance (Qwen-3B, layer 24)

| Train → Eval | F1_macro | recall_no_tool |
|---|---|---|
| native → native | **0.9441** | 0.9093 |
| native → sysprompt | 0.8760 | **0.9349** |
| sysprompt → native | 0.9032 | 0.7870 |
| sysprompt → sysprompt | **0.9464** | 0.9152 |

**Template invariance ratio (recall_no_tool basis):**
- Generation drop (sysprompt 0.846 → native 0.633): **−0.213**
- Probe drop (worst case = sysprompt → native, 0.9152 → 0.7870): **−0.128**
- **Ratio: 1.66× more invariant.**

The asymmetry sysprompt→native > native→sysprompt is genuine: the
sysprompt template trains a stronger no-tool feature that doesn't fully
transfer to native.

## 4. Cross-model transfer (3-way: Llama, Qwen-3B, Phi)

3 models × all pairs, Ridge alignment with leakage-free α, 3 seeds.
Source: `phase1/cross_model/transfer_results.csv`.

| Pair | F1_macro | Retention vs target |
|---|---|---|
| llama → llama (in-model) | 0.9092 ± 0.006 | — |
| qwen → qwen (in-model) | 0.9309 ± 0.009 | — |
| phi → phi (in-model) | 0.9310 ± 0.003 | — |
| llama → qwen | 0.9117 | 97.9% |
| llama → phi | 0.9086 | 97.6% |
| qwen → llama | 0.9037 | 99.4% |
| qwen → phi | 0.9264 | 99.5% |
| phi → llama | 0.8911 | 98.0% |
| phi → qwen | 0.9160 | 98.4% |

**All 6 cross-model transfers retain 97.6–99.5%** of in-model probe
performance. Mean drop **0.014 ± 0.007** (1.4 pp), max drop 2.2 pp
(llama → phi). Retention here is uncalibrated against a random-orthogonal
null baseline — see §5 caveat.

**CKA pairwise:**
- llama ↔ qwen: 0.509
- llama ↔ phi: 0.489
- phi ↔ qwen: 0.584

All three pairs show moderate linear representational similarity
(CKA 0.49–0.58); the Phi↔Qwen CKA actually exceeds Llama↔Qwen, suggesting
Phi and Qwen share more linear structure than initially assumed.

**Probe-direction correlation (alignment-free, Pearson r on test projections):**
- llama ↔ phi: r = 0.911 ± 0.002
- llama ↔ qwen: r = 0.903 ± 0.002
- phi ↔ qwen: r = 0.926 ± 0.007

All p ≈ 0 at n = 522. This correlation does not depend on Ridge or any
other alignment fit — it's the unconditioned correlation between two
independently-trained probes' projections of the same test points. It
is the cleanest single piece of evidence that different probes are
discovering related directions.

**CCA dimensionality ablation:**

| d_CCA | llama→phi | llama→qwen | phi→qwen |
|---|---|---|---|
| 4 | 0.588 (63.2%) | 0.518 (55.7%) | 0.554 (59.5%) |
| 8 | 0.605 (65.1%) | 0.525 (56.4%) | 0.539 (57.9%) |
| 16 | 0.597 (64.2%) | 0.541 (58.1%) | 0.534 (57.3%) |
| 32 | 0.609 (65.5%) | 0.567 (60.9%) | 0.573 (61.5%) |
| 64 | 0.617 (66.3%) | 0.594 (63.8%) | 0.583 (62.6%) |
| 128 | 0.631 (67.9%) | 0.621 (66.7%) | 0.602 (64.7%) |

Retention vs in-model baseline in parentheses. CCA at d=128 retains
65–68% of in-model performance vs Ridge alignment which retains 97–99%.
CCA's orthogonal-subspace constraint discards non-shared variance that
Ridge captures. The tool-use signal is partially captured in a
low-dimensional shared subspace (~4 dimensions explain 56–63% retention),
but full transfer requires the unconstrained Ridge alignment matrix.

## 5. Cross-model transfer (5-way: + Qwen-7B, Mistral-7B)

20 cross-model pairs across Llama-3.2-3B / Qwen2.5-3B-native /
Phi-3.5-mini / Qwen2.5-7B-bf16 / Mistral-7B-bf16. Source:
`phase2/cross_model_5way/transfer_results.csv`.

**Tokenizer caveat.** Qwen-3B and Qwen-7B share the same tokenizer.
For those two pairs, the Ridge alignment set consists of token-identical
prompts; only the post-embedding hidden states differ. That is a
strictly easier alignment problem than a cross-tokenizer pair where
prompt boundaries themselves change. The 2 same-family pairs (qwen-3b
↔ qwen-7b, both directions) are reported separately from the 18 fully
cross-architecture pairs.

**No null-baseline calibration.** Retention is computed as
`transferred_F1 / target_in_model_F1`, but no random-orthogonal-map
control bounds what retention is achievable from noise alone. 5/20
pairs show retention >100% (max 101.30% qwen→mistral-7b, 4 of 5 with
target = mistral-7b which has the lowest in-model F1 = 0.9078). This
is consistent with sample-noise on a weak-target probe rather than
super-universal transfer. Treat the retention number as a qualitative
ordering claim; the alignment-free probe-direction correlation
(r = 0.89–0.93, see below) is the cleaner load-bearing signal for the
universality argument.

| Metric | All 20 pairs | 18 cross-arch pairs (excl. qwen-3b ↔ qwen-7b) |
|---|---|---|
| Mean retention | 98.89% | **98.76%** |
| Median retention | 98.45% | 98.41% |
| Min retention | 96.49% (llama → qwen-7b) | **96.49%** (unchanged) |
| Max retention | 101.30% (qwen → mistral-7b) | 101.30% |
| Pairs ≥ 95% | 20/20 | **18/18** |
| Pairs ≥ 90% | 20/20 | 18/18 |

**In-model F1 (3-seed mean):** Llama 0.9092, Qwen-3B 0.9309, Phi 0.9310,
Qwen-7B 0.9337, Mistral-7B 0.9078.

**CKA pairwise (10 pairs):**

| Pair | CKA |
|---|---|
| llama ↔ qwen-3b | 0.509 |
| llama ↔ phi | 0.489 |
| llama ↔ qwen-7b | 0.492 |
| llama ↔ mistral-7b | 0.410 |
| qwen-3b ↔ phi | 0.584 |
| qwen-3b ↔ qwen-7b | **0.806** (same-architecture, highest) |
| qwen-3b ↔ mistral-7b | 0.446 |
| phi ↔ qwen-7b | 0.491 |
| phi ↔ mistral-7b | **0.681** (unexpectedly strong) |
| qwen-7b ↔ mistral-7b | 0.413 |

CKA range 0.41–0.81; same-architecture cross-scale (Qwen-3B ↔ Qwen-7B)
highest at 0.81 as expected. No model is geometrically dissimilar.

**Direction correlations (3 seeds, all 10 pairs in r = 0.89–0.93 range):**
- mistral-7b ↔ phi: r = 0.924 (highest among Mistral pairs)
- qwen-3b ↔ qwen-7b: r = 0.932 (highest cross-scale)

All p ≈ 0 at n = 522.

**Headline:** *"Probes trained independently on 5 models project test
points onto directions that correlate at Pearson r = 0.89–0.93 across
all 10 pairs (alignment-free). Ridge-aligned cross-model transfer
retains 96.5–101.3% F1 across 18 cross-architecture pairs (mean 98.76%);
this retention number is uncalibrated against a random-orthogonal null
baseline and should be cited with that caveat."*

## 6. Cross-scale Qwen 3B ↔ 7B

Source: `phase2/cross_scale/{transfer_results.csv, summary.json}`. Layer
choices: 3B L24, 7B L20 (this run; the 5-way matrix uses 7B L22 — the
two numbers are not directly comparable).

| Direction | F1_macro | Retention |
|---|---|---|
| in-model 3B (L24) | 0.9365 | — |
| in-model 7B-bf16 (L22) | 0.9425 | — |
| 3B → 7B | **0.9353** | **99.2%** |
| 7B → 3B | **0.9183** | **98.1%** |
| Direction correlation | r = 0.909 ± 0.020 | — |
| CKA(3B, 7B) | **0.806** | — |
| Shuffled baseline | 0.496 | — |

This is the strongest cross-model case in the matrix — Qwen-3B and
Qwen-7B share a tokenizer, so the alignment problem reduces to mapping
post-embedding hidden states rather than handling tokenization
differences. Cite §5's cross-architecture pairs as the load-bearing
universality evidence; this section establishes a clean upper bound.

## 7. Probe vs LoRA fine-tune

All on the saved seed=42 BFCL test split (n=522).

| Method | Llama F1_macro | Qwen F1_macro | recall_no_tool (Llama / Qwen) | Latency_full median (Llama / Qwen) |
|---|---|---|---|---|
| Base (zero-shot) | 0.690 [worst-case 0.540]† | 0.807 [worst-case 0.733]† | 0.367 / 0.568 | 492 ms / 550 ms |
| Probe 5-fold CV | **0.912 ± 0.007** | **0.936 ± 0.004** | 0.875 / 0.891 | **20.7 ms / 21.2 ms**‡ |
| Probe same-test 3 seeds | **0.926 ± 0.002** | 0.920 ± 0.007 | 0.901 / 0.909 | (probe latency same) |
| LoRA fine-tune +Glaive | **0.940** | **0.952** | 0.888 / 0.935 | 394 ms / 416 ms |
| LoRA BFCL-only (no Glaive) | 0.885 | — | 0.852 | (frozen) |

† **Parser-bound interval.** Base zero-shot F1 depends on the
regex/JSON parser's choice for ambiguous responses.
`f1_macro_if_ambiguous_flipped` is the worst case where every
"ambiguous_default_no_tool" response would have flipped class. Llama-base:
7.85% ambig → F1 swings 0.690 → 0.540. Qwen-base: 7.5pp swing
(0.807 → 0.733). LoRA-FT models are robust (Llama-FT: 0.940 → 0.942 with
0.19% ambig). Report the interval [worst, default] for base lines, not a
single point estimate.

‡ **Latency cross-comparison caveat.** The 20.7 / 21.2 ms probe number
is from `benchmark_pipeline.py` on a synthetic ~83-token prompt; the FT
394 / 416 ms number is from `eval_finetune.py` on the full 522 BFCL test
prompts (median, max_new_tokens=512). Different prompt distributions,
different `max_new_tokens` defaults. The apples-to-apples comparison
lives in §10b ("Real BFCL prompts").

**Headline claims:**

1. **Same training data, same n=522 test split:** probe 0.912–0.926 vs
   FT 0.885 (Llama, BFCL-only training for both) — probe wins by ~3–4 pp
   on like-for-like comparison. The 0.926 is `same-test 3 seeds` (probe
   trained on the same train slice the FT used); 0.912 is the stratified
   5-fold CV.
2. **+Glaive data advantage:** FT with 5× more training negatives
   (BFCL+Glaive 12.4K) gives **+1.4 pp** over the same-test probe (Llama
   0.926 → 0.940) and the headline F1 0.940/0.952. The advantage is
   data, not architecture — the probe never sees Glaive data, so this
   is a strict data-budget comparison.
3. **End-to-end speedup:** probe **14–22× faster** than generation on
   canonical short prompt; **34–70× faster** on real BFCL prompts in
   the medium bucket (see §10).

## 8. Calibration

| Metric | Llama | Qwen |
|---|---|---|
| ECE (10 bins) | 0.032 | 0.025 |
| Confident (P > 0.9 ∨ P < 0.1) | 81.9% | 81.5% |
| Confident accuracy | 96.7% | 97.6% |
| Uncertain (0.4 < P < 0.6) | 3.3% | 2.4% |
| Uncertain accuracy | 52.9% | 56.8% |

Source: `phase2/benchmark/{model}/benchmark.json`.

## 9. Length-robustness ablation

For each of n=522 BFCL test samples, prepend K random (user,
assistant_ack) turn pairs from the BFCL train pool. Target user request
and toolset unchanged. Source: `phase2/long_prompt_ood/{model}_k{K}/metrics.json`.

**Important: this is not OOD.** Filler turns are sampled from
`splits["train_42"]`, on which the probe was trained. This experiment
isolates *prompt-length sensitivity* from content distribution shift;
the probe has seen the filler content. Cite as a length-robustness
ablation, not as out-of-distribution generalization.

| K | Llama F1_macro | Llama recall_no_tool | Llama AUC | Qwen F1_macro | Qwen recall_no_tool | Qwen AUC | Median prompt length (Llama / Qwen) |
|---|---|---|---|---|---|---|---|
| 0 (baseline) | **0.9040** | 0.8757 | 0.9623 | **0.9265** | 0.9231 | 0.9785 | 535 / 491 |
| 2 | 0.7544 | 0.8698 | 0.8784 | 0.8382 | **0.9527** | 0.9581 | 634 / 605 |
| 4 | 0.7368 | **0.9053** | 0.8809 | 0.8348 | 0.9586 | 0.9588 | 750 / 717 |
| 8 | 0.6620 | 0.8876 | 0.8401 | 0.8186 | **0.9704** | 0.9466 | 977 / 947 |

**Key findings:**

1. **Gating decision survives** — `recall_no_tool` stable or improves
   with prompt length (Llama 0.86–0.91 across K=0..8; Qwen 0.92 → 0.97).
   The probe still routes no-tool queries correctly when the user
   request is at the end of a 2× longer prompt.
2. **F1_macro drops monotonically** — Llama −24 pp / Qwen −11 pp at K=8.
   Drop is asymmetric: false-positive rate on tool-needed samples rises
   (over-prediction of "no tool"); no-tool detection unchanged.
   Recoverable by val-tuned threshold.
3. **AUC robustness is model-specific** — Llama AUC −12 pp; Qwen only
   −3 pp. Qwen's native-tools template is more length-invariant than
   Llama's sysprompt template.

**Headline:** *"Under prompt-length expansion (up to 2× training median)
the probe's gating signal preserves the no-tool decision (recall_no_tool
stable at 0.87–0.97). F1_macro drops 11–24 pp due to threshold-calibration
drift on the tool-needed class; recoverable by length-aware threshold
tuning."*

## 10. Latency

### 10a. Synthetic short prompt (~200 tok)

| Model | Probe ms | Gen ms | Speedup |
|---|---|---|---|
| Llama-3.2-3B | 20.9 | 293.3 | **14.1×** |
| Qwen2.5-3B | 21.3 | 471.6 | **22.2×** |

Source: `phase2/benchmark/pipeline{,_qwen}/full_pipeline_latency.json`.

The probe runs the full forward through layer L26 / L24 (the layer the
probe lives on), then applies the linear classifier on the last-token
hidden state. Generation runs the same forward and then
autoregressively decodes until natural EOS — under greedy decoding with
native tool-call format, output saturates at ~30 tokens regardless of
the `max_new_tokens` budget (verified in §10c). The speedup is the cost
of the autoregressive decode loop the probe avoids.

### 10b. Real BFCL prompts (median-of-medians)

| Bucket | n (Llama / Qwen) | Llama speedup_median | Qwen speedup_median |
|---|---|---|---|
| medium | 10 / 10 | **34.3×** | **70.3×** |
| long | 10 / 10 | **32.6×** | 20.9× |
| xlong | 10 / 10 | 7.6× | 10.6× |

The short bucket has n=3 (Llama) and n=1 (Qwen), so its per-bucket
speedup is not statistically meaningful and is omitted from the
headline. The xlong bucket shows the smallest speedup because long
prompts are dominated by the prefill forward pass (which the probe also
performs), and the autoregressive decode tail is a smaller fraction of
the total wall-clock.

**Citable headline:** *"On real BFCL prompts in the medium bucket
(n=10), the probe is 34× faster on Llama and 70× faster on Qwen than
greedy generation. Speedup falls to 8–11× on the xlong bucket where
prefill dominates."*

### 10c. Output-token axis (Llama greedy, canonical short prompt)

| max_new_tokens | Probe ms | Gen ms | Speedup |
|---|---|---|---|
| 32 | 20.8 | 295.6 | 14.2× |
| 128 | 20.8 | 296.3 | 14.2× |
| 256 | 20.8 | 309.5 | 14.9× |
| 512 | 20.8 | 301.4 | 14.5× |

Under greedy decoding with the native tool-call format, Llama generates
~30 tokens regardless of `max_new_tokens` budget. Generation time
saturates at ~300 ms because the EOS hits before the budget. The probe
is independent of output length by construction. Production use cases
that require longer outputs (e.g., natural-language tool descriptions)
would push the speedup above 14×.

## 11. Learning curve

3-seed mean F1_macro on test, train_size subsampled stratified from full
BFCL train (max 2,431).

### Llama-3.2-3B (hidden_dim = 3072)

| Train size | samples / param | F1_macro |
|---|---|---|
| 200 | 0.07 | 0.882 ± 0.005 |
| 500 | 0.16 | 0.896 ± 0.003 |
| 1000 | 0.33 | 0.910 ± 0.008 |
| **1500** | **0.49** | **0.913 ± 0.013** |
| 2000 | 0.65 | 0.918 ± 0.009 |
| 2431 | 0.79 | 0.915 ± 0.019 |

**Plateau at ~1500 samples**: F1 drift from 1500 → 2431 is +0.002 (within
fold variance). Strong evidence of non-overfitting at the 0.79
sample/param ratio.

### Qwen2.5-3B-native (hidden_dim = 2048)

| Train size | samples / param | F1_macro |
|---|---|---|
| 200 | 0.10 | 0.906 ± 0.008 |
| 500 | 0.24 | 0.914 ± 0.016 |
| 1000 | 0.49 | 0.916 ± 0.002 |
| **1500** | **0.73** | **0.926 ± 0.001** |
| 2000 | 0.98 | 0.929 ± 0.006 |
| 2431 | 1.19 | 0.938 ± 0.006 |

**Slower plateau** for Qwen — F1 still improving from 1500 → 2431 by
+1.2 pp. Adding more data would likely help further; the smaller
hidden_dim (2048) means the probe is more data-bounded.

## 12. Activation patching (causal direction test)

Steering at the probe layer (Llama L26, Qwen L24) on n=150 no-tool test
samples. Random-direction control: K=10 seeds for Llama (1000–1009),
K=3 seeds for Qwen (1000–1002). Output classified by strict JSON-only
matcher (headline) and lenient regex (sanity). Source:
`phase3/activation_patching/{model}/{steering,random_baseline}.csv` and
`steering_summary.json`.

### 12a. Probe direction vs random control at α=20 (strict classifier)

| Model | Probe-direction flip rate (Wilson 95% CI) | Random per-seed strict flip rates | Random-max (CI) | Probe / random max |
|---|---|---|---|---|
| Llama-3.2-3B (L26) | **0.067 [0.037, 0.118]** | K=10: [0.007, 0.013, 0.020, 0.027, 0.007, 0.020, 0.020, 0.020, 0.020, 0.020] | 0.027 [0.010, 0.067] | 2.5× over worst, ~3.8× over mean |
| Qwen2.5-3B (L24) | **0.127 [0.083, 0.189]** | K=3: [0.007, 0.027, 0.000] | 0.027 [0.010, 0.067] | 4.7× over worst, ~11.5× over mean |

The probe direction's α=20 flip rate lies above *every* per-seed
random-direction flip rate for both models, so the direction-specific
ordering claim holds in both cases.

**Asymmetric strength of evidence:**

- **Qwen — supports causal claim.** Probe Wilson CI [0.083, 0.189] and
  random-max CI [0.010, 0.067] **do not overlap** (gap ≈ 1.6 pp). The
  effect (12.7%) is ~5× the strongest random direction. Caveat: only
  K=3 random seeds; replication with K=10 would tighten the random-max
  distribution further.
- **Llama — suggestive but not conclusive.** Probe Wilson CI [0.037,
  0.118] and random-max CI [0.010, 0.067] **overlap on [0.037, 0.067]**
  (~3 pp overlap). The probe beats every individual random seed, but
  per-sample uncertainty at n=150 does not rule out a strong random
  direction matching the probe at this n. K=10 random seeds were run
  for Llama, so this is not a power problem on the random side — the
  probe's effect itself is small relative to binomial noise on n=150.
  A larger N (~500 no-tool samples) or a stronger α (>20) would resolve
  Llama; both are runnable on existing infrastructure.

The "tool-use direction is causal" claim is therefore conditioned per
model: Qwen demonstrates a clean direction-specific causal effect;
Llama is consistent with the hypothesis but lacks the statistical
separation to reject the null at n=150.

### 12b. Polarity asymmetry (n=100 tool-needed samples, negative α)

| α | Llama L26 suppression rate (CI95) | Qwen L24 suppression rate (CI95) |
|---|---|---|
| 0 | 0.000 [0.000, 0.037] | 0.000 [0.000, 0.037] |
| −10 | 0.000 [0.000, 0.037] | 0.030 [0.010, 0.085] |
| −20 | **0.020** [0.006, 0.070] | **0.060** [0.028, 0.125] |

Qwen shows real but modest negative-α suppression (6.0% at α=−20). Llama
is at the noise floor (2.0%, CI includes 0.6%). The asymmetry between
positive-α steering (12.7% flip on no-tool) and negative-α suppression
(6.0% on tool-needed) for Qwen is *suggestive* of tool-needed samples
having a stronger natural representation than no-tool samples, but at
n=100 with a 6% effect this interpretation is one effect-size
measurement away from noise. Cite as a hypothesis to follow up, not as
established asymmetry.
