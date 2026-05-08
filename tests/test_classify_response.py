"""Tests for classify_response (eval_finetune.py) and classify_strict
(activation_patching.py).

Both classifiers are load-bearing for the binary tool-call vs no-tool
metric used in the probe-vs-FT comparison and the Phase 3 steering flip
rates. They turn raw LLM output into the same {0, 1} label space the
probe predicts. A regression here would silently shift every "same-test"
baseline number.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.activation_patching import classify_strict  # noqa: E402
from scripts.eval_finetune import classify_response  # noqa: E402


# ─── eval_finetune.classify_response (lenient) ──────────────────────────────


def test_lenient_json_tool_call():
    label, reason = classify_response('{"name": "get_weather", "arguments": {}}')
    assert label == 1
    assert "json" in reason


def test_lenient_qwen_native_tool_call():
    label, reason = classify_response('<tool_call>\n{"name": "x"}\n</tool_call>')
    assert label == 1
    assert reason == "json_call"


def test_lenient_refusal():
    label, reason = classify_response("I don't have a function for that task.")
    assert label == 0
    assert reason == "refusal"


def test_lenient_empty_string():
    label, reason = classify_response("")
    assert label == 0
    assert reason == "empty"


def test_lenient_ambiguous_default_no_tool():
    # No tool-call markers, no refusal patterns → default 0
    label, reason = classify_response("The capital of France is Paris.")
    assert label == 0
    assert reason == "ambiguous_default_no_tool"


def test_lenient_natural_call_caught():
    # "Let me call the get_weather function" — natural language tool-call.
    label, _ = classify_response("I will call the get_weather function for you.")
    assert label == 1


# ─── activation_patching.classify_strict (JSON-only) ────────────────────────


def test_strict_json_tool_call():
    label, reason = classify_strict('{"name": "get_weather", "arguments": {}}')
    assert label == 1


def test_strict_ignores_natural_language_call():
    # The strict classifier MUST NOT treat "I'll call the function" as a tool call.
    # This is the very thing classify_strict was added for (see docstring in
    # activation_patching.py).
    label, _ = classify_strict("I will call the get_weather function for you.")
    assert label == 0


def test_strict_qwen_tool_call_marker():
    label, reason = classify_strict("<tool_call>{\"name\":\"x\"}</tool_call>")
    assert label == 1
    assert reason == "json_call"


def test_strict_empty_string():
    label, _ = classify_strict("")
    assert label == 0
