"""Smoke tests for the cached probe weights.

These tests are skipped if the H5/probe artefacts aren't present (CI on a
fresh checkout would skip them; local dev with extracted hidden states will
run them). The intent is a *regression detector* — if anyone refactors the
probe-loading code or re-extracts hidden states with an incompatible
recipe, the F1 will drop visibly.

Note: the cached probes were trained on an earlier (right-truncated) H5
and the H5 was later refreshed to left-truncated. Applying the cached
probe to the new H5 therefore yields a number ~1.5 pp lower than the
published 5-fold CV F1. The threshold here (≥0.85 macro) is set to catch
catastrophic regressions, not to pin a specific paper number — those live
in `results/phase1/robustness/<model>/kfold_cv.csv`.
"""

from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent

PROBE_PATHS = {
    "llama-3.2-3b": REPO / "results/phase3/probes/llama-3.2-3b_L26.pt",
    "qwen2.5-3b-native": REPO / "results/phase3/probes/qwen2.5-3b-native_L24.pt",
}
H5_PATHS = {
    "llama-3.2-3b": REPO / "data/hidden_states/llama-3.2-3b/bfcl_v4.h5",
    "qwen2.5-3b-native": REPO / "data/hidden_states/qwen2.5-3b-native/bfcl_v4.h5",
}
SPLITS = REPO / "data/splits/bfcl_v4_splits.npz"


def _have_artefacts(model_key: str) -> bool:
    return (
        PROBE_PATHS[model_key].exists()
        and H5_PATHS[model_key].exists()
        and SPLITS.exists()
    )


@pytest.mark.parametrize("model_key,layer", [
    ("llama-3.2-3b", 26),
    ("qwen2.5-3b-native", 24),
])
def test_cached_probe_metadata(model_key, layer):
    if not PROBE_PATHS[model_key].exists():
        pytest.skip(f"Cached probe missing: {PROBE_PATHS[model_key]}")
    import torch
    payload = torch.load(PROBE_PATHS[model_key], weights_only=False, map_location="cpu")
    assert payload["model_key"] == model_key
    assert int(payload["layer"]) == layer
    state = payload["state_dict"]
    assert "weight" in state and "bias" in state
    w = state["weight"].squeeze(0).float()
    assert w.dim() == 1, f"probe weight should be 1-D, got shape {tuple(w.shape)}"
    # Probe norm sanity: Llama ≈ 2.52, Qwen ≈ 1.57 in our trained checkpoints.
    norm = float(w.norm())
    assert 0.5 < norm < 5.0, f"probe norm out of expected range: {norm}"


@pytest.mark.parametrize("model_key,layer", [
    ("llama-3.2-3b", 26),
    ("qwen2.5-3b-native", 24),
])
def test_cached_probe_test_f1_above_floor(model_key, layer):
    if not _have_artefacts(model_key):
        pytest.skip(f"Hidden-state artefacts missing for {model_key}")

    import h5py
    import torch
    from sklearn.metrics import f1_score

    payload = torch.load(PROBE_PATHS[model_key], weights_only=False, map_location="cpu")
    w = payload["state_dict"]["weight"].squeeze(0).float().numpy()
    b = float(payload["state_dict"]["bias"].squeeze().float())

    splits = np.load(SPLITS, allow_pickle=True)
    test_idx = np.sort(splits["test_42"])

    with h5py.File(H5_PATHS[model_key], "r") as f:
        X_test = f["hidden_last"][test_idx, layer, :]
        y_test = f["label_irrelevance"][test_idx].astype(int)

    logits = X_test @ w + b
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs > 0.5).astype(int)
    f1m = f1_score(y_test, preds, average="macro")

    # Floor of 0.85 catches catastrophic regressions while tolerating the
    # ~1.5 pp shift between earlier-trained probes and refreshed hidden states.
    # The published 5-fold CV F1 lives in results/phase1/robustness/<model>/kfold_cv.csv.
    assert f1m >= 0.85, f"{model_key} cached probe F1_macro = {f1m:.4f} < 0.85 floor"
