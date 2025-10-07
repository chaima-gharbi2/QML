from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .qkernels import fidelity_kernel


@dataclass
class RunConfig:
    train_sizes: List[int]
    test_size: float = 0.2
    random_state: int = 123
    feature_map_names: Tuple[str, ...] = ("Z", "Y", "Y-ZZ", "Z-ZZ")
    ent_scale: float = 1.0
    standardize: bool = True


def compute_confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"accuracy": acc, "f1": f1, "fpr": fpr, "tpr": tpr}


def evaluate_models_vs_train_size(X: np.ndarray, y: np.ndarray, cfg: RunConfig) -> Dict[str, List[Dict[str, float]]]:
    rng = np.random.default_rng(cfg.random_state)
    results: Dict[str, List[Dict[str, float]]] = {}

    # Pre-split once to simulate held-out test set
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
    )

    scaler = None
    if cfg.standardize:
        scaler = StandardScaler()
        X_train_full = scaler.fit_transform(X_train_full)
        X_test = scaler.transform(X_test)

    # Classical baseline with RBF kernel
    key_cls = "classical_rbf"
    results[key_cls] = []
    for ts in cfg.train_sizes:
        idx = rng.choice(len(X_train_full), size=min(ts, len(X_train_full)), replace=False)
        clf = SVC(kernel="rbf", C=1.0, gamma="scale", probability=False, random_state=cfg.random_state)
        clf.fit(X_train_full[idx], y_train_full[idx])
        y_pred = clf.predict(X_test)
        results[key_cls].append({"train_size": int(len(idx)), **compute_confusion_metrics(y_test, y_pred)})

    # Quantum-like kernels
    for fmap in cfg.feature_map_names:
        key = f"qk_{fmap}"
        results[key] = []
        for ts in cfg.train_sizes:
            idx = rng.choice(len(X_train_full), size=min(ts, len(X_train_full)), replace=False)
            # Precompute Gram matrices
            Xtr = X_train_full[idx]
            K_train = fidelity_kernel(Xtr, name=fmap, ent_scale=cfg.ent_scale)
            # Train precomputed kernel SVM (kernel='precomputed')
            clf = SVC(kernel='precomputed', C=1.0)
            clf.fit(K_train, y_train_full[idx])
            # Compute test Gram: K(X_test, X_train)
            # Build mixed Gram efficiently
            n_test = X_test.shape[0]
            n_train = Xtr.shape[0]
            K_test = np.empty((n_test, n_train))
            # Precompute angles for all samples by reusing function (could be optimized)
            from .qkernels import feature_map_angles, overlap_single_sample
            ang_tr = [feature_map_angles(Xtr[i], name=fmap, ent_scale=cfg.ent_scale) for i in range(n_train)]
            for i in range(n_test):
                ang_te = feature_map_angles(X_test[i], name=fmap, ent_scale=cfg.ent_scale)
                for j in range(n_train):
                    ol = overlap_single_sample(ang_te, ang_tr[j])
                    K_test[i, j] = ol * ol
            y_pred = clf.predict(K_test)
            results[key].append({"train_size": int(len(idx)), **compute_confusion_metrics(y_test, y_pred)})

    return results
