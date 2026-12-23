"""Read the shared, zero-based validation fold IDs from a training table."""

import numpy as np
import pandas as pd


def get_predefined_folds(train_df, n_splits):
    """Return positional train/validation indices, or None for legacy inputs."""
    if "cv_fold" not in train_df:
        return None

    fold_ids = pd.to_numeric(train_df["cv_fold"], errors="raise")
    if (n_splits < 2 or fold_ids.isna().any()
            or set(fold_ids.unique()) != set(range(n_splits))):
        raise ValueError(f"cv_fold must contain every integer from 0 to {n_splits - 1} "
                         "and no other or missing values")

    if "scaffold" in train_df:
        # Ringless molecules share the empty scaffold, read as NaN by pandas.
        groups = train_df["scaffold"].fillna("")
        if fold_ids.groupby(groups).nunique().gt(1).any():
            raise ValueError("A scaffold is assigned to multiple cv_fold values")

    labels = fold_ids.to_numpy()
    return [(np.flatnonzero(labels != k), np.flatnonzero(labels == k))
            for k in range(n_splits)]
