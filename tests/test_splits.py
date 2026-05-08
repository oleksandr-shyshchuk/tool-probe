"""Determinism + structural tests for src/data/splits.py."""

import numpy as np

from src.data.splits import group_split, stratified_split


def _toy_dataset(n=300, seed=0):
    rng = np.random.default_rng(seed)
    cats = rng.choice(
        ["simple", "multiple", "irrelevance", "live_simple", "live_irrelevance"],
        size=n,
    )
    labels = (cats == "irrelevance") | (cats == "live_irrelevance")
    return cats, labels.astype(int)


def test_stratified_split_disjoint_and_full_coverage():
    cats, labels = _toy_dataset(n=300, seed=0)
    train, val, test = stratified_split(cats, labels, seed=42)
    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)
    assert len(train) + len(val) + len(test) == 300


def test_stratified_split_deterministic():
    cats, labels = _toy_dataset(n=300, seed=0)
    a = stratified_split(cats, labels, seed=42)
    b = stratified_split(cats, labels, seed=42)
    for ai, bi in zip(a, b):
        assert np.array_equal(ai, bi)


def test_stratified_split_preserves_class_ratio():
    cats, labels = _toy_dataset(n=300, seed=0)
    train, val, test = stratified_split(cats, labels, seed=42)
    pos_total = labels.sum()
    pos_test = labels[test].sum()
    expected_test_pos = pos_total * (len(test) / 300)
    # within ±1 of the expected count
    assert abs(pos_test - expected_test_pos) <= 1


def test_group_split_no_group_overlap():
    rng = np.random.default_rng(1)
    n = 400
    groups = rng.integers(0, 50, size=n).astype(str)
    labels = rng.integers(0, 2, size=n)

    train, val, test = group_split(groups, labels, seed=42)
    train_g = set(groups[train])
    val_g = set(groups[val])
    test_g = set(groups[test])
    assert train_g.isdisjoint(test_g), "group leakage between train and test"
    assert train_g.isdisjoint(val_g), "group leakage between train and val"
    assert val_g.isdisjoint(test_g), "group leakage between val and test"


def test_group_split_deterministic():
    rng = np.random.default_rng(1)
    n = 400
    groups = rng.integers(0, 50, size=n).astype(str)
    labels = rng.integers(0, 2, size=n)

    a = group_split(groups, labels, seed=42)
    b = group_split(groups, labels, seed=42)
    for ai, bi in zip(a, b):
        assert np.array_equal(ai, bi)
