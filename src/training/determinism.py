"""Determinism helpers for probe training.

`set_deterministic_seed` seeds Python's random, NumPy, and PyTorch generators
and turns on cuDNN determinism plus PyTorch's deterministic-algorithms guard.
The guard runs in `warn_only=True` mode so kernels without a deterministic
implementation (e.g. some scatter_add variants) emit a warning instead of
crashing — full reproducibility on supported ops, no surprise failures on
unsupported ones.

`seed_from` is a deterministic, cross-run-stable replacement for the
`abs(hash((...,))) % (2**31)` idiom used to derive per-experiment training
seeds. Python randomises string hashing by default (`PYTHONHASHSEED=random`),
so `hash(("kfold", layer, fold_i))` returns different ints in different
processes. Using `seed_from(...)` (md5-based) gives the same int on every
run, so per-fold / per-seed initialisations reproduce exactly across runs.
"""

import hashlib
import os
import random

import numpy as np
import torch


def seed_from(*args) -> int:
    """Return a deterministic non-negative 31-bit int derived from `args`.

    Uses md5 over the repr of the argument tuple, so the same `args` give the
    same int across Python invocations regardless of `PYTHONHASHSEED`. Replaces
    `abs(hash(args)) % (2**31)`, which depends on string-hash randomisation.
    """
    payload = repr(args).encode("utf-8")
    digest = hashlib.md5(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def set_deterministic_seed(seed: int) -> None:
    """Seed all RNGs and enable cuDNN/PyTorch deterministic modes.

    Call this at the top of any script that trains a probe; per-experiment
    seeding inside loops should still call `torch.manual_seed(local_seed)`
    afterwards. This function is safe to call multiple times.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # PYTHONHASHSEED only takes effect for *new* Python processes; setting it
    # here cannot affect string hashing in the current interpreter. We still
    # set it so that any subprocess (e.g. DataLoader workers, subprocess.run)
    # inherits a fixed value. Within this process, use `seed_from` instead of
    # raw `hash()` for any seed derivation.
    os.environ.setdefault("PYTHONHASHSEED", "0")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
