# Exploratory results

This directory holds artifacts from experiments that do **not** appear in
the headline numbers (see [`../../docs/results.md`](../../docs/results.md)).
They are kept here for reproducibility and as starting points for future
work — but each has a methodological caveat that disqualifies it from
the canonical results.

If you are reading the README or the docs and looking for these numbers,
they intentionally aren't there. Cite results from this directory only
with the caveats below explicitly disclosed.

## `when2call/` and `ft_ood/`

Probe and LoRA-FT evaluated zero-shot on
[NVIDIA When2Call](https://huggingface.co/datasets/nvidia/When2Call).

**Caveat: not a clean OOD benchmark.** When2Call is documented by NVIDIA
as derived from the BFCL v2 Live category. BFCL v4 Live (1,311 of the
3,475 training samples here) overlaps that source. We did not run a
prompt-overlap or paraphrase-overlap check between When2Call and the
BFCL v4 Live training pool, so transferred performance here cannot be
interpreted as out-of-distribution generalization without that check.

The numbers (probe F1 ≈ 0.74–0.79, FT F1 ≈ 0.74–0.82 across mappings)
are kept as reference for future work that constructs a real OOD test
set. Treat them as "near-distribution" or "related-distribution"
evaluation, not OOD.

## `multiturn/` and `multiturn_layer_sweep/`

Hidden states extracted from synthesized multi-turn conversations.

**Caveat: prior tool-call turns are placeholders, not ground-truth.**
The script
[`scripts/collect_hidden_states_multiturn.py`](../../scripts/collect_hidden_states_multiturn.py)
inserts assistant tool-call turns with `arguments: "{}"` and tool-result
turns with `content: '{"result": "ok"}'`, because real arguments and
results require BFCL's stateful sandbox which is not in this pipeline.
The probe therefore sees a synthetic conversational shape, not a
realistic multi-turn distribution. Probe behavior on these prompts
informs prompt-shape robustness only; do not cite as multi-turn
performance.

A real multi-turn evaluation would need to run BFCL's sandbox to
populate prior turns, then re-extract hidden states.

## How to ignore this directory cleanly

`run.sh` and the canonical pipeline do not depend on anything in
`exploratory/`. Removing the directory has no effect on the headline
numbers. The scripts that produced these artifacts
(`scripts/eval_ood.py`, `scripts/eval_finetune_ood.py`,
`scripts/collect_hidden_states_multiturn.py`,
`scripts/multiturn_eval.py`) are also kept as reference but are not
called from `run.sh`.
