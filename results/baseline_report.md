# Baseline Report: BFCL v4 Evaluation

Run date: 2026-04-22
Hardware: NVIDIA GeForce RTX 5080 (Blackwell, sm_120), 16 GB VRAM
Precision: bfloat16
PyTorch: 2.11.0+cu130

## Models

- **Llama-3.2-3B-Instruct** (28 layers, hidden_dim=3072)
- **Qwen2.5-3B-Instruct** (36 layers, hidden_dim=2048)

## Accuracy Results (BFCL v4 AST)

| Category | Llama-3.2-3B | Qwen2.5-3B (sys prompt) | Qwen2.5-3B (native tools) |
|----------|-------------|------------------------|--------------------------|
| simple_python | 59.0% | 92.8% | **95.0%** |
| multiple | 57.0% | **94.0%** | 92.0% |
| parallel | 58.5% | 59.5% | **75.5%** |
| parallel_multiple | 49.5% | 55.0% | **80.0%** |
| irrelevance | 63.7% | **84.6%** | 63.3% |
| **Overall** | **58.0%** | **79.9%** | **82.8%** |

### Template Impact (Qwen)

Using tokenizer's native `tools=` parameter vs stuffing tools in system prompt:
- **parallel +16pp, parallel_multiple +25pp** — native template dramatically improves multi-call
- **irrelevance -21pp** — native template biases toward calling tools, hurts refusal
- **0 parse errors** vs 17 — eliminates double-brace `{{...}}` issue entirely

## Latency Results

| Category | Samples | Llama median | Llama tok/s | Qwen median | Qwen tok/s |
|----------|---------|-------------|-------------|-------------|------------|
| simple_python | 400 | 395 ms | 91 | 431 ms | 85 |
| multiple | 200 | 427 ms | 86 | 439 ms | 82 |
| parallel | 200 | 1014 ms | 89 | 939 ms | 85 |
| parallel_multiple | 200 | 1802 ms | 91 | 1011 ms | 85 |
| irrelevance | 240 | 522 ms | 92 | 353 ms | 85 |

## Failure Mode Analysis

### Llama-3.2-3B (58.0% overall)

Top error types:
- **type_error:simple — 31**: Model passes numbers as strings ("450" instead of 450).
- **parallel:cannot_find_match — 25**: Generated tool call doesn't match ground truth.
- **parallel:wrong_count — 12**: Wrong number of parallel function calls.
- **parse_error — 5**: Raw text output couldn't be parsed.

### Qwen2.5-3B native (82.8% overall)

With native template, remaining errors:
- **parallel:wrong_count** — still the main weakness for parallel calls
- **value_error** — wrong parameter values
- **0 parse errors** (fixed by native template)

## Irrelevance Detection

| Metric | Llama-3.2-3B | Qwen (sys prompt) | Qwen (native) |
|--------|-------------|-------------------|---------------|
| Correctly refused | 153/240 (63.7%) | 203/240 (84.6%) | 152/240 (63.3%) |
| False positive | 87/240 (36.3%) | 37/240 (15.4%) | 88/240 (36.7%) |

Note: Native tool template makes Qwen equally aggressive as Llama in calling tools. This is a prompt-level effect, not a capability difference.

## Hidden States Extraction Test

Model: Llama-3.2-3B-Instruct
Samples: 100 (from xLAM-60k)
Layers extracted: 0, 7, 14, 21, 27 (evenly spaced)
Shape per layer: (100, 3072)
Time: 4 seconds
Extrapolated time for 60k: ~40 minutes

## Probe Pipeline Smoke Test

Trained linear and MLP probes on 100-sample micro-extraction:
- **relevance task**: 100% (trivially — all xLAM samples have tool calls, no negatives)
- **tool_selection task**: 0% (100 samples, 252 labels — far too sparse)
- Confirms: need full 60k extraction + mixed relevance/irrelevance data for meaningful results

## Implications for Probing (Phase 1)

1. **Llama as primary probe target** — higher hidden_dim (3072), fewer layers (28), systematic type errors create clear signal for probes.
2. **Irrelevance classification** is highest-value target: probe predicting "no tool needed" saves entire inference cost.
3. **Template effects are orthogonal** — Qwen's irrelevance detection varies 63-85% purely from prompt format, suggesting the model "knows" but prompt biases the output. A probe on hidden states could capture the true capability.
4. **Parallel call count** is second target — both models struggle (~55-80% depending on template).
5. **Qwen as ablation model** — proves method generalizes across architectures.
