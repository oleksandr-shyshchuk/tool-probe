"""Stratified data splitting for probe training.

Splits by category to prevent data leakage within semantically similar groups.
"""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit


def stratified_split(
    categories: np.ndarray,
    labels: np.ndarray,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create stratified train/val/test split indices.

    Stratifies on (category, label) to ensure balanced representation.

    Returns:
        (train_idx, val_idx, test_idx) arrays of integer indices
    """
    # Create composite stratification key
    strat_key = np.array([f"{c}_{lab}" for c, lab in zip(categories, labels)])

    # First split: separate test
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_val_idx, test_idx = next(sss_test.split(np.zeros(len(labels)), strat_key))

    # Second split: separate val from train
    val_ratio_adjusted = val_ratio / (1 - test_ratio)
    strat_key_tv = strat_key[train_val_idx]
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio_adjusted, random_state=seed)
    train_idx_local, val_idx_local = next(sss_val.split(np.zeros(len(train_val_idx)), strat_key_tv))

    train_idx = train_val_idx[train_idx_local]
    val_idx = train_val_idx[val_idx_local]

    return train_idx, val_idx, test_idx


def group_split(
    groups: np.ndarray,
    labels: np.ndarray,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split ensuring no function group appears in both train and test.

    Groups are identifiers (e.g., hashed function schemas) — all samples
    sharing a group go to the same split.

    Returns:
        (train_idx, val_idx, test_idx) arrays of integer indices
    """
    # First split: separate test (by group)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(np.zeros(len(labels)), labels, groups))

    # Second split: separate val from train (by group)
    val_ratio_adjusted = val_ratio / (1 - test_ratio)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_ratio_adjusted, random_state=seed)
    groups_tv = groups[train_val_idx]
    labels_tv = labels[train_val_idx]
    train_idx_local, val_idx_local = next(
        gss_val.split(np.zeros(len(train_val_idx)), labels_tv, groups_tv)
    )

    train_idx = train_val_idx[train_idx_local]
    val_idx = train_val_idx[val_idx_local]

    return train_idx, val_idx, test_idx
