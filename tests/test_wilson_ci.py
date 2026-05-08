"""Tests for the Wilson 95% CI helper used in Phase 3 activation patching.

`wilson_ci` underpins every flip-rate / suppression-rate CI we report
(e.g. 6.7% [3.7, 11.8]). The arithmetic is short, so a smoke test against
analytical values prevents silent regressions if anyone refactors it.
"""

import sys
from pathlib import Path

# Make scripts/ importable so this test does not depend on PYTHONPATH gymnastics.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.activation_patching import wilson_ci  # noqa: E402


def test_wilson_ci_zero_events():
    # 0/n: lower bound is clamped to 0 in the implementation but float arithmetic
    # may leave a sub-1e-15 residual — both are "zero" for our purposes.
    low, high = wilson_ci(0, 100)
    assert low < 1e-10
    assert 0.0 < high < 0.05  # 0/100 → ~[0, 0.0370]


def test_wilson_ci_all_events():
    # n/n must give a CI ending at 1
    low, high = wilson_ci(100, 100)
    assert high == 1.0
    assert 0.95 < low < 1.0


def test_wilson_ci_phase3_llama_alpha20_strict():
    # Llama probe @ α=20 strict flip rate = 10/150 → CI [3.7%, 11.8%]
    # (K=10 probe seeds, 15 base prompts each).
    low, high = wilson_ci(10, 150)
    assert abs(low - 0.0366) < 1e-3
    assert abs(high - 0.1184) < 1e-3


def test_wilson_ci_phase3_qwen_alpha20_strict():
    # Qwen probe @ α=20 strict flip = 19/150 → CI [8.3%, 18.9%]
    low, high = wilson_ci(19, 150)
    assert abs(low - 0.083) < 2e-3
    assert abs(high - 0.189) < 2e-3


def test_wilson_ci_zero_n():
    # Edge case: avoid div-by-zero
    low, high = wilson_ci(0, 0)
    assert low == 0.0 and high == 0.0
