"""
splitting.py - repeated stratified train/validation/test splits.

Each fold has a true validation slice for threshold tuning and a separate
out-of-fold test slice for reporting.  This differs from public repeated
K-fold solutions that set ``idx_val=None`` and never tune the threshold inside
the official evaluation loop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

N_SPLITS = 5
N_REPEATS = 3
VALIDATION_SIZE = 0.18


def split_data(
    y: np.ndarray,
    df: pd.DataFrame | None = None,
    random_state: int = 123,
) -> list[tuple[np.ndarray, np.ndarray | None, np.ndarray]]:
    """Return repeated stratified folds with train, validation, and test ids."""
    _ = df
    idx_all = np.arange(len(y))
    splits: list[tuple[np.ndarray, np.ndarray | None, np.ndarray]] = []

    for repeat in range(N_REPEATS):
        outer = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=random_state + 97 * repeat,
        )
        for train_val_idx, idx_test in outer.split(idx_all, y):
            idx_train, idx_val = train_test_split(
                train_val_idx,
                test_size=VALIDATION_SIZE,
                random_state=random_state + 97 * repeat + len(splits),
                stratify=y[train_val_idx],
            )
            splits.append(
                (
                    np.asarray(idx_train, dtype=int),
                    np.asarray(idx_val, dtype=int),
                    np.asarray(idx_test, dtype=int),
                )
            )

    return splits
