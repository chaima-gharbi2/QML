from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class NanoDatasetConfig:
    num_samples: int = 300
    num_features: int = 4  # we can map to 4 qubits directly
    class_ratio: float = 0.5  # fraction belonging to class 1
    seed: Optional[int] = 42
    class_sep: float = 1.0  # controls separation / overlap
    noise: float = 0.1  # Gaussian noise std


def generate_nanoparticle_dataset(cfg: NanoDatasetConfig) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a simple numeric dataset mimicking nanoparticle properties with two classes.

    Features could represent e.g., diameter, zeta potential, absorption peak, and crystallinity.
    We generate two Gaussian clusters with tunable separation and noise.
    """
    rng = np.random.default_rng(cfg.seed)
    num_pos = int(cfg.num_samples * cfg.class_ratio)
    num_neg = cfg.num_samples - num_pos

    # Base means for 2 classes in num_features-dim space
    base_dir = rng.normal(size=(cfg.num_features,))
    base_dir /= np.linalg.norm(base_dir) + 1e-12

    mean_pos = +0.5 * cfg.class_sep * base_dir
    mean_neg = -0.5 * cfg.class_sep * base_dir

    cov = np.eye(cfg.num_features)

    X_pos = rng.multivariate_normal(mean_pos, cov, size=num_pos)
    X_neg = rng.multivariate_normal(mean_neg, cov, size=num_neg)

    X = np.vstack([X_pos, X_neg])
    y = np.hstack([np.ones(num_pos, dtype=int), np.zeros(num_neg, dtype=int)])

    # Add isotropic noise
    X += rng.normal(scale=cfg.noise, size=X.shape)

    # Shuffle
    idx = rng.permutation(cfg.num_samples)
    return X[idx], y[idx]


def load_csv_two_class(path: str, label_column: str | int) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    y = df[label_column].values
    X = df.drop(columns=[label_column]).values if isinstance(label_column, str) else df.drop(df.columns[label_column], axis=1).values
    # If labels are not in {0,1}, binarize by first unique value as positive
    uniques = np.unique(y)
    if len(uniques) != 2:
        raise ValueError("CSV must contain exactly two classes for binary classification")
    mapping = {uniques[0]: 0, uniques[1]: 1}
    y = np.vectorize(mapping.get)(y)
    return X.astype(float), y.astype(int)
