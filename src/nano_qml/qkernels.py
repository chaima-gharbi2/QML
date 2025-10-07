from __future__ import annotations

import numpy as np
from typing import Callable, Literal

# Simple, simulator-free analytic quantum feature maps inspired by Pauli rotations.
# We approximate the fidelity kernel K_ij = |<phi(x_i)|phi(x_j)>|^2 by constructing
# an embedding S(x) as parameterized rotations and using product formulae.

FeatureMapName = Literal["Y", "Z", "Y-ZZ", "Z-ZZ"]


def _normalize_features(x: np.ndarray) -> np.ndarray:
    # Scale features to [0, 1] per sample for stable angles, then center.
    if x.ndim == 1:
        xr = x.copy()
        denom = (np.max(xr) - np.min(xr)) or 1.0
        xr = (xr - np.min(xr)) / denom
        return xr - 0.5
    mins = x.min(axis=1, keepdims=True)
    maxs = x.max(axis=1, keepdims=True)
    denom = np.maximum(maxs - mins, 1e-9)
    xr = (x - mins) / denom
    return xr - 0.5


def feature_map_angles(x: np.ndarray, name: FeatureMapName, ent_scale: float = 1.0) -> dict:
    """
    Compute rotation and coupling angles for a lightweight feature map model.
    - Y: apply RY(pi*x)
    - Z: apply RZ(pi*x)
    - Y-ZZ: apply RY then ZZ couplings with weights
    - Z-ZZ: apply RZ then ZZ couplings with weights
    """
    xr = _normalize_features(x)
    angles = {
        "ry": None,
        "rz": None,
        "zz": None,  # upper triangular coupling matrix weights
    }
    if name in ("Y", "Y-ZZ"):
        angles["ry"] = np.pi * xr
    if name in ("Z", "Z-ZZ"):
        angles["rz"] = np.pi * xr
    if "ZZ" in name:
        d = xr.shape[-1]
        zz = np.zeros((d, d))
        for i in range(d):
            for j in range(i + 1, d):
                # simple bilinear coupling based on feature interaction
                zz[i, j] = ent_scale * np.pi * xr[..., i] * xr[..., j]
        angles["zz"] = zz
    return angles


def overlap_single_sample(ang_i: dict, ang_j: dict) -> float:
    """
    Closed-form surrogate for <phi(x_i)|phi(x_j)> assuming commuting blocks.
    This is not an exact circuit simulation but captures trends: local rotations and
    entangling ZZ couplings reduce overlap when inputs differ.
    """
    # Local contributions
    def local_overlap(a_i, a_j):
        # For RY, overlap per qubit ~ cos((ai - aj)/2)
        # For RZ, phase-only; magnitude 1; mix with Y via cosine of differences
        if a_i is None and a_j is None:
            return 1.0
        if a_i is None:
            a_i = 0.0
        if a_j is None:
            a_j = 0.0
        delta = a_i - a_j
        return np.cos(0.5 * delta)

    # Aggregate per qubit
    d = None
    if ang_i.get("ry") is not None:
        d = ang_i["ry"].shape[-1]
    elif ang_i.get("rz") is not None:
        d = ang_i["rz"].shape[-1]
    elif ang_j.get("ry") is not None:
        d = ang_j["ry"].shape[-1]
    elif ang_j.get("rz") is not None:
        d = ang_j["rz"].shape[-1]
    if d is None:
        return 1.0

    ol = 1.0
    for q in range(d):
        ry_i = ang_i.get("ry")
        ry_j = ang_j.get("ry")
        rz_i = ang_i.get("rz")
        rz_j = ang_j.get("rz")
        term_y = local_overlap(ry_i[q] if ry_i is not None else None, ry_j[q] if ry_j is not None else None)
        term_z = 1.0  # magnitude unaffected; modulate slightly by rz diffs
        if rz_i is not None or rz_j is not None:
            dz = (0.0 if rz_i is None else rz_i[q]) - (0.0 if rz_j is None else rz_j[q])
            term_z = 1.0 - 0.1 * (1.0 - np.cos(0.5 * dz))  # gentle penalty
        ol *= term_y * term_z

    # ZZ coupling penalty on differences
    def coupling_penalty(zz_i, zz_j):
        if zz_i is None and zz_j is None:
            return 1.0
        if zz_i is None:
            zz_i = 0.0
        if zz_j is None:
            zz_j = 0.0
        delta = zz_i - zz_j
        # compress with cosine product heuristic
        return np.prod(1.0 - 0.2 * (1.0 - np.cos(0.5 * delta)))

    zz_i = ang_i.get("zz")
    zz_j = ang_j.get("zz")
    if (zz_i is not None) or (zz_j is not None):
        if isinstance(zz_i, float):
            zz_i_mat = zz_i
        else:
            zz_i_mat = zz_i
        if isinstance(zz_j, float):
            zz_j_mat = zz_j
        else:
            zz_j_mat = zz_j
        # Multiply penalty across pairs
        d = ol
        pen = 1.0
        if isinstance(zz_i_mat, np.ndarray) or isinstance(zz_j_mat, np.ndarray):
            zi = zz_i_mat if isinstance(zz_i_mat, np.ndarray) else 0.0
            zj = zz_j_mat if isinstance(zz_j_mat, np.ndarray) else 0.0
            if isinstance(zi, float) or isinstance(zj, float):
                pen *= coupling_penalty(zi, zj)
            else:
                assert zi.shape == zj.shape or isinstance(zj, float) or isinstance(zi, float)
                if isinstance(zj, float):
                    zj = np.zeros_like(zi) + zj
                if isinstance(zi, float):
                    zi = np.zeros_like(zj) + zi
                diffs = zi - zj
                pen = np.prod(1.0 - 0.2 * (1.0 - np.cos(0.5 * diffs)))
        else:
            pen *= coupling_penalty(zz_i_mat, zz_j_mat)
        ol *= pen

    return float(np.clip(ol, -1.0, 1.0))


def fidelity_kernel(X: np.ndarray, name: FeatureMapName = "Z", ent_scale: float = 1.0) -> np.ndarray:
    n, d = X.shape
    # Precompute angles
    angs = [feature_map_angles(X[i], name=name, ent_scale=ent_scale) for i in range(n)]
    K = np.empty((n, n), dtype=float)
    for i in range(n):
        K[i, i] = 1.0
    for i in range(n):
        for j in range(i + 1, n):
            ol = overlap_single_sample(angs[i], angs[j])
            Kij = ol * ol  # fidelity
            K[i, j] = Kij
            K[j, i] = Kij
    # Numerical stabilization
    K += 1e-8 * np.eye(n)
    return K


def fidelity_kernel_func(name: FeatureMapName = "Z", ent_scale: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    return lambda X: fidelity_kernel(X, name=name, ent_scale=ent_scale)
