"""Determinism tests for src/training/determinism.py.

`seed_from()` is the cross-process-stable seed derivation used everywhere
to keep experiment IDs reproducible. These tests guard the contract: same
args → same int across runs, regardless of `PYTHONHASHSEED`.
"""

import os
import subprocess
import sys

from src.training.determinism import seed_from


def test_seed_from_returns_31_bit_int():
    s = seed_from("kfold", 26, 0)
    assert isinstance(s, int)
    assert 0 <= s < 2**31


def test_seed_from_is_deterministic_within_process():
    a = seed_from("kfold", 26, 0)
    b = seed_from("kfold", 26, 0)
    assert a == b


def test_seed_from_differs_for_different_args():
    a = seed_from("kfold", 26, 0)
    b = seed_from("kfold", 26, 1)
    c = seed_from("kfold", 24, 0)
    assert a != b
    assert a != c
    assert b != c


def test_seed_from_stable_across_processes_with_random_hashseed():
    """The whole point of `seed_from` is to NOT depend on PYTHONHASHSEED.

    Spawn two subprocesses with PYTHONHASHSEED=random and verify they produce
    the same seed for the same args.
    """
    code = (
        "from src.training.determinism import seed_from; "
        "print(seed_from('kfold', 26, 0))"
    )
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "random"
    out1 = subprocess.check_output([sys.executable, "-c", code], env=env).strip()
    env["PYTHONHASHSEED"] = "random"
    out2 = subprocess.check_output([sys.executable, "-c", code], env=env).strip()
    assert out1 == out2, f"seed_from is hashseed-dependent: {out1} vs {out2}"
