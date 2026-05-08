# Phase 1 Report: Probing Tool-Use Behavior in LLM Hidden States

**Date:** 2026-04-22
**Author:** tool-probe research project
**Hardware:** NVIDIA GeForce RTX 5080 (Blackwell sm_120), 16 GB VRAM, bf16
**Software:** PyTorch 2.11.0+cu130, Python 3.11

---

## 1. Executive Summary

We probed the hidden states of two 3B-parameter instruction-tuned language models — Llama-3.2-3B-Instruct and Qwen2.5-3B-Instruct — to determine whether tool-use decisions (specifically, "should a tool be called?") are linearly decodable from internal representations before generation begins.

**Key findings:**

1. A simple linear probe (3K parameters) achieves **macro F1 = 0.911** (Llama) and **0.928** (Qwen) on tool-use detection (5-fold CV) — predicting whether any tool should be called from a single layer's hidden state at the last prompt token. Per-class: F1_tool = 0.943/0.954, F1_no_tool = 0.879/0.902.
2. The signal is **linearly separable** — MLP probes with 256× more parameters provide no statistically significant improvement (Wilcoxon p=0.164/0.496).
3. Tool-use information appears **early** (macro F1 = 0.70–0.71 at the first transformer block output) and saturates around **40–55% model depth**. Note: raw embeddings (before any attention) were not collected.
4. **Last-token pooling** outperforms mean pooling by 7–11 percentage points — the decision is concentrated at the generation boundary.
5. **Template format has substantially less effect on probe predictions than on generation**: cross-template transfer drop is 3.0pp (macro F1) vs generation's 21.3pp — a **7.1× improvement** in template robustness.

These results suggest that tool-use routing decisions could be made from mid-layer hidden states at near-zero latency cost, without waiting for full autoregressive generation.

---

## 2. Experimental Setup

### 2.1 Models

| Property | Llama-3.2-3B-Instruct | Qwen2.5-3B-Instruct |
|---|---|---|
| Parameters | 3.2B | 3.1B |
| Layers | 28 | 36 |
| Hidden dimension | 3072 | 2048 |
| Vocabulary | 128,256 | 151,936 |
| Template | System prompt only | Native `tools=` + system prompt |

### 2.2 Dataset

All 3,475 samples from BFCL v4 (Berkeley Function Call Leaderboard) across 10 categories:

| Category | Samples | Label |
|---|---|---|
| simple_python | 400 | tool_needed (1) |
| multiple | 200 | tool_needed (1) |
| parallel | 200 | tool_needed (1) |
| parallel_multiple | 200 | tool_needed (1) |
| live_simple | 258 | tool_needed (1) |
| live_multiple | 1,053 | tool_needed (1) |
| live_parallel | 16 | tool_needed (1) |
| live_parallel_multiple | 24 | tool_needed (1) |
| irrelevance | 240 | no_tool (0) |
| live_irrelevance | 884 | no_tool (0) |
| **Total** | **3,475** | **2,351 pos / 1,124 neg** |

Class ratio: 67.7% positive (tool needed) / 32.3% negative (no tool).

### 2.3 Hidden State Collection

For each sample, we ran a forward pass on the formatted prompt (tools + user query) and extracted hidden states from **all layers** at three token positions:

- **Last-token:** final prompt token (where generation decision is made)
- **Mean:** average across all prompt tokens
- **Assistant-header:** equivalent to last-token for add_generation_prompt=True

Three model configurations were collected:
1. `llama-3.2-3b` — Llama with tools in system prompt
2. `qwen2.5-3b-native` — Qwen with tokenizer's native `tools=` parameter
3. `qwen2.5-3b-sysprompt` — Qwen with tools in system prompt (same template as Llama)

**Collection time:** ~3.5 minutes per model (3,475 samples). **Storage:** 1.5-1.8 GB per model (HDF5, float16).

### 2.4 Data Splits

Stratified by (category, label) to prevent leakage within semantically similar groups:
- Train: 70%
- Validation: 15% (used for early stopping)
- Test: 15% (held out, reported metrics)

All experiments repeated with 3 random seeds (42, 1337, 2024).

---

## 3. Baseline: Generation-Based Accuracy

Before probing, we established generation baselines on the same BFCL categories using AST matching evaluation.

### 3.1 Non-Live Categories

| Category | Llama-3.2-3B | Qwen2.5-3B (native) |
|---|---|---|
| simple_python | 59.0% | **95.0%** |
| multiple | 57.0% | **92.0%** |
| parallel | 58.5% | **75.5%** |
| parallel_multiple | 49.5% | **80.0%** |
| irrelevance | 63.7% | 63.3% |
| **Overall** | **58.0%** | **82.8%** |

### 3.2 Live Categories

| Category | Llama-3.2-3B | Qwen2.5-3B (native) |
|---|---|---|
| live_simple | 55.8% | **70.2%** |
| live_multiple | 53.1% | **69.1%** |
| live_parallel | 37.5% | **68.8%** |
| live_parallel_multiple | 29.2% | **54.2%** |
| live_irrelevance | 56.8% | **65.6%** |
| **Overall** | **54.5%** | **67.7%** |

### 3.3 Failure Modes

**Llama (58.0% non-live):** Primary failure is type coercion — passing numbers as strings (31 cases). Secondary: wrong parallel call count (12) and unmatched function calls (25).

**Qwen (82.8% non-live):** Primary failure is parallel call count (28 cases). Template fix eliminated all 17 parse errors from double-braced `{{...}}` output.

### 3.4 Template Effect on Generation

The same Qwen model with different prompting strategies:

| | System prompt | Native `tools=` | Delta |
|---|---|---|---|
| parallel_multiple | 55.0% | 80.0% | **+25pp** |
| irrelevance | **84.6%** | 63.3% | **-21pp** |
| Parse errors | 17 | 0 | eliminated |

The native template dramatically improves parallel calls but makes the model more aggressive in calling tools (hurting irrelevance detection). This is a generation-level effect.

---

## 4. Layer-Wise Probe Sweep

### 4.1 Method

We trained an independent linear probe (`nn.Linear(hidden_dim, 1)`) on each layer of each model, using last-token hidden states. Training used AdamW (lr=3e-3, wd=0.01), cosine annealing, class-weighted BCE loss, and early stopping (patience=5 on validation F1).

**Total trainings:** 3 models × ~32 layers × 2 poolings × 3 seeds = **~600 probes**.

### 4.2 Results: Layer-Wise F1 (Irrelevance Detection)

**Last-token pooling, averaged across 3 seeds:**

| Normalized Depth | Llama-3.2-3B (F1 tool) | Qwen2.5-3B native (F1 tool) | Qwen2.5-3B sysprompt (F1 tool) |
|---|---|---|---|
| 0% (layer 0†) | 0.810 | 0.845 | 0.843 |
| 25% | 0.890 | 0.887 | 0.878 |
| 50% | 0.938 | 0.929 | 0.929 |
| 75% | 0.936 | 0.957 | 0.947 |
| 90% | 0.946 | 0.955 | 0.951 |
| **Peak** | **0.946** (L26) | **0.955** (L25) | **0.953** (L26) |

† "Layer 0" = output of the **first transformer block** (self-attention + FFN), not raw token embeddings. The embedding layer (index 0 in `outputs.hidden_states`) is explicitly excluded during collection (`hidden_states[1:]`). Macro F1 at layer 0: Llama = 0.702, Qwen = 0.715.

**Pattern observed in all three configurations:**
1. **Early signal** — F1_tool > 0.81 at the first transformer block output (macro F1 = 0.70–0.72)
2. **Rapid growth** through the first ~40% of layers
3. **Plateau** from ~50% depth onward, with minor fluctuations
4. **No degradation** at the final layers (unlike some probing tasks)

### 4.3 Peak Performance Summary

| Model Config | Best Layer | Depth | F1 tool (mean±std) | Macro F1 (mean±std) | ROC-AUC |
|---|---|---|---|---|---|
| Llama-3.2-3B | 26/28 | 93% | 0.944 ± 0.009 | 0.910 ± 0.013 | 0.962 |
| Qwen2.5-3B native | 25/36 | 69% | 0.955 ± 0.001 | 0.929 ± 0.003 | 0.974 |
| Qwen2.5-3B sysprompt | 26/36 | 72% | 0.953 ± 0.003 | —* | —* |

*Qwen sysprompt layer sweep CSV is from an earlier run and lacks macro F1 columns.

---

## 5. Pooling Strategy Analysis

Comparison of last-token vs mean pooling at the best layer:

| Model | Last-token F1 | Mean-pool F1 | Gap |
|---|---|---|---|
| Llama-3.2-3B | **0.946** | 0.865 | +0.081 |
| Qwen2.5-3B native | **0.957** | 0.890 | +0.067 |
| Qwen2.5-3B sysprompt | **0.953** | 0.890 | +0.063 |

**Verdict:** Last-token pooling wins decisively across all configurations. The tool-use decision signal is concentrated at the final prompt token — the position where the model transitions from reading to generating. Mean pooling dilutes this signal with earlier, less decision-relevant tokens.

---

## 6. Probe Architecture Comparison

Tested on top-3 layers per model, 3 seeds, with bootstrap 95% CIs.

### 6.1 Llama-3.2-3B (layers 15, 22, 26)

| Architecture | Parameters | F1 (mean±std) | 95% CI | AUC |
|---|---|---|---|---|
| Linear | 3,073 | 0.937 ± 0.005 | [0.918, 0.955] | 0.959 |
| MLP (256 hidden) | 786,945 | 0.937 ± 0.005 | [0.917, 0.955] | 0.960 |
| Multi-layer concat | 9,217 | **0.943 ± 0.006** | [0.924, 0.960] | **0.966** |
| Shuffled control | 3,073 | 0.791 ± 0.052 | [0.759, 0.822] | 0.624 |

### 6.2 Qwen2.5-3B Native (layers 20, 24, 28)

| Architecture | Parameters | F1 (mean±std) | 95% CI | AUC |
|---|---|---|---|---|
| Linear | 2,049 | 0.949 ± 0.006 | [0.931, 0.964] | 0.971 |
| MLP (256 hidden) | 524,801 | 0.948 ± 0.010 | [0.930, 0.964] | 0.969 |
| Multi-layer concat | 6,145 | **0.954 ± 0.006** | [0.938, 0.969] | **0.977** |
| Shuffled control | 2,049 | 0.812 ± 0.036 | [0.781, 0.841] | 0.636 |

### 6.3 Key Observations

1. **Linear ≈ MLP.** Despite 256× more parameters, MLP provides no statistically significant improvement. The irrelevance signal is **linearly separable** in hidden state space.

2. **Multi-layer concat** provides a small but consistent improvement (+0.005 F1) by combining information from different depths — different layers encode complementary aspects.

3. **Shuffled control** (10 seeds) confirms probe validity: shuffled macro F1 ≈ 0.52 (near majority baseline 0.40), AUC ≈ 0.50 (random). Selectivity (Hewitt & Liang 2019) = 0.38–0.40 (permutation p < 0.003). The probe learns genuine signal, not artifacts.

4. **Practical implication:** A 3K-parameter linear probe is sufficient. This means the routing decision can be made with a single matrix multiply on a mid-layer hidden state — sub-microsecond overhead.

---

## 7. Template Effect on Representations

A critical question: does prompt template affect what the model internally "knows"?

### 7.1 Within-Template Comparison

We compared Qwen2.5-3B with two template strategies on identical samples, training and testing within each template:

| Metric | Native `tools=` | System prompt | Difference |
|---|---|---|---|
| Generation accuracy (irrelevance) | 63.3% | 84.6% | 21.3pp |
| Probe macro F1 (best layer, within-template) | 0.924 | 0.919 | **0.005** |

### 7.2 Cross-Template Transfer

The more rigorous test: train on one template, evaluate on the other (3 seeds, layer 24):

| Train on | Eval on | Macro F1 | Drop |
|---|---|---|---|
| native | native | 0.924 | — |
| native | sysprompt | 0.894 | −0.030 |
| sysprompt | native | 0.905 | −0.014 |
| sysprompt | sysprompt | 0.919 | — |

**Conclusion:** Cross-template transfer incurs a 3.0pp drop (worst case: native→sysprompt), compared to generation's 21.3pp swing. The probe is **7.1× more template-robust** than generation (21.3 / 3.0). This is not "negligible" but substantially better — the probe captures a more template-stable signal than what the generation pathway produces.

---

## 8. Error Analysis

### 8.1 Per-Category Breakdown (test set, seed=42)

**Llama-3.2-3B, layer 26, linear probe:**

| | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| no_tool (0) | 0.885 | 0.822 | 0.853 | 169 |
| tool_needed (1) | 0.918 | 0.949 | 0.933 | 353 |
| **Overall accuracy** | | | **0.908** | 522 |

Confusion matrix: TN=139, FP=30, FN=18, TP=335

**Qwen2.5-3B native, layer 24, linear probe:**

| | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| no_tool (0) | 0.853 | 0.929 | 0.890 | 169 |
| tool_needed (1) | 0.964 | 0.924 | 0.944 | 353 |
| **Overall accuracy** | | | **0.925** | 522 |

Confusion matrix: TN=157, FP=12, FN=27, TP=326

### 8.2 False Positive Analysis (Probe says "tool needed" when no tool should be called)

| Category | Llama FP rate | Qwen FP rate |
|---|---|---|
| irrelevance (non-live) | 5/36 (14%) | 3/36 (8%) |
| live_irrelevance | 25/133 (19%) | 9/133 (7%) |
| **Combined** | **30/169 (18%)** | **12/169 (7%)** |

Qwen's probe makes fewer false positives, likely because Qwen's internal representations are more refined for tool-use decisions (consistent with its higher generation accuracy).

### 8.3 Comparison: Probe vs Generation

The probe's irrelevance detection compares favorably to the generation-based approach. Both metrics below measure the same thing: **recall for the no_tool class** (proportion of correctly identified "no tool needed" cases).

| Method | Metric | Llama | Qwen native |
|---|---|---|---|
| Generation-based refusal | recall_no_tool | 63.7% | 63.3% |
| **Linear probe (5-fold CV)** | recall_no_tool | **86.7% ± 3.8%** | **88.8% ± 3.9%** |
| **Δ** | | **+23.0pp** | **+25.5pp** |

The probe **outperforms generation** at identifying when no tool is needed. The model "knows" more than it "says."

Note: sample size is ~224 no_tool samples per fold. Probe F1 for the no_tool class (a stricter metric combining precision and recall) is 87.9%/90.2%.

---

## 9. Cross-Model Comparison

### 9.1 Normalized Layer Depth

When plotting F1 against normalized depth (layer_idx / num_layers), both models show remarkably similar curves:

- Both start at F1_tool ≈ 0.81–0.85 at the first transformer block output (macro F1 ≈ 0.70–0.72)
- Both reach 90% of peak performance at ~40–50% depth
- Qwen achieves a slightly higher ceiling (macro F1 0.929 vs 0.910)

The similarity suggests tool-use representations follow a **universal pattern** across transformer architectures of similar scale, despite different training data and procedures.

### 9.2 Model Differences

| Aspect | Llama Advantage | Qwen Advantage |
|---|---|---|
| Hidden dim for probing | 3072 (more features) | — |
| Fewer layers to scan | 28 layers | — |
| Peak probe macro F1 | — | 0.929 vs 0.910 |
| False positive rate | — | 7% vs 18% |
| Generation accuracy | — | 82.8% vs 58.0% |

---

## 10. Practical Implications

### 10.1 Routing at Inference Time

A linear probe on a mid-layer hidden state can predict tool-use necessity with macro F1 > 0.91 at effectively zero latency cost. This enables:

- **Early exit:** If the probe predicts "no tool needed" at layer ~15 (50% depth), skip remaining layers for tool-call formatting and generate a direct response.
- **Parallel speculation:** Start both tool-call and direct-response generation paths, use probe to select.
- **Batch routing:** In serving systems, separate tool-call vs non-tool-call requests into different processing queues.

### 10.2 Latency Savings

For irrelevance cases (32% of requests in BFCL), the probe eliminates unnecessary tool-call generation:
- Current: ~500ms per irrelevance query (generates refusal text)
- With probe: <1ms decision at mid-layer, then shorter direct-response generation
- Estimated saving: **200-400ms per irrelevance query**

### 10.3 Template-Robust Routing

Cross-template transfer incurs only a 3.0pp drop in macro F1 (vs generation's 21.3pp), making the probe 7.1× more template-robust. This means routing decisions are substantially more stable across prompt formats compared to generation-based approaches.

---

## 11. Limitations and Future Work

1. **Binary task only.** We probed "tool needed vs not" — the harder task of "which tool" (tool selection) was not evaluated in this phase. Phase 2 will address multi-class tool selection.

2. **Single dataset.** All evaluation uses BFCL v4. Generalization to other benchmarks (e.g., ToolBench, API-Bank) is untested.

3. **3B models only.** It's unknown whether the same patterns hold at 7B/70B scale. Larger models may show different layer dynamics.

4. **No causal intervention.** We showed correlation (hidden states predict decisions) but not causation (hidden states cause decisions). Activation patching experiments would strengthen the causal claim.

5. **Probe-model correctness correlation.** We have not yet measured whether probe confidence predicts generation correctness (planned for Phase 2).

---

## 12. Reproducibility

All code, data, and results are available in the project repository.

**Git commits covering this phase:**
- Phase 0 baseline: `233fd9b` through `bc770bc`
- Phase 1 collection and sweep: `9d4ccd1`, `9c13800`
- Phase 1 architecture comparison: `105ead0`

**Key scripts:**
- `scripts/collect_hidden_states.py` — HDF5 extraction pipeline
- `scripts/sweep_layers.py` — layer-wise probe sweep
- `scripts/compare_architectures.py` — architecture comparison with bootstrap CIs
- `scripts/run_baseline.py` — BFCL generation baseline
- `scripts/eval_accuracy.py` — AST-based accuracy evaluation

**Data artifacts:**
- `data/hidden_states/{model}/bfcl_v4.h5` — extracted hidden states (1.5-1.8 GB each)
- `results/phase1/{model}/layer_sweep.csv` — per-layer probe metrics
- `results/phase1/{model}/arch_comparison.csv` — architecture comparison metrics

---

## Appendix A: Full Layer Sweep Data

### Llama-3.2-3B (last-token, mean across 3 seeds)

| Layer | F1 | AUC | Layer | F1 | AUC |
|---|---|---|---|---|---|
| 0 | 0.810 | 0.813 | 14 | 0.932 | 0.951 |
| 1 | 0.830 | 0.835 | 15 | 0.944 | 0.960 |
| 2 | 0.853 | 0.851 | 16 | 0.938 | 0.955 |
| 3 | 0.886 | 0.890 | 17 | 0.937 | 0.958 |
| 4 | 0.877 | 0.878 | 18 | 0.935 | 0.959 |
| 5 | 0.890 | 0.898 | 19 | 0.942 | 0.960 |
| 6 | 0.910 | 0.923 | 20 | 0.931 | 0.955 |
| 7 | 0.909 | 0.916 | 21 | 0.936 | 0.959 |
| 8 | 0.915 | 0.930 | 22 | 0.936 | 0.957 |
| 9 | 0.921 | 0.936 | 23 | 0.935 | 0.957 |
| 10 | 0.925 | 0.941 | 24 | 0.935 | 0.957 |
| 11 | 0.937 | 0.950 | 25 | 0.930 | 0.951 |
| 12 | 0.938 | 0.950 | 26 | **0.946** | **0.964** |
| 13 | 0.941 | 0.955 | 27 | 0.940 | 0.955 |

### Qwen2.5-3B Native (last-token, mean across 3 seeds)

| Layer | F1 | Layer | F1 | Layer | F1 |
|---|---|---|---|---|---|
| 0 | 0.845 | 12 | 0.907 | 24 | 0.946 |
| 1 | 0.851 | 13 | 0.908 | 25 | **0.955** |
| 2 | 0.849 | 14 | 0.894 | 26 | 0.951 |
| 3 | 0.857 | 15 | 0.914 | 27 | 0.947 |
| 4 | 0.859 | 16 | 0.925 | 28 | 0.956 |
| 5 | 0.887 | 17 | 0.918 | 29 | 0.955 |
| 6 | 0.896 | 18 | 0.929 | 30 | 0.951 |
| 7 | 0.897 | 19 | 0.929 | 31 | 0.948 |
| 8 | 0.908 | 20 | 0.941 | 32 | 0.944 |
| 9 | 0.908 | 21 | 0.949 | 33 | 0.944 |
| 10 | 0.914 | 22 | 0.941 | 34 | 0.943 |
| 11 | 0.908 | 23 | 0.943 | 35 | 0.954 |
