from __future__ import annotations

import os
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List


def plot_metrics_vs_train_size(results: Dict[str, List[dict]], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    metrics = ["accuracy", "f1"]
    for m in metrics:
        plt.figure(figsize=(7, 5))
        for key, rows in results.items():
            xs = [r["train_size"] for r in rows]
            ys = [r[m] for r in rows]
            plt.plot(xs, ys, marker="o", label=key)
        plt.xlabel("Training size")
        plt.ylabel(m.upper())
        plt.title(f"{m.upper()} vs Training Size")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{m}_vs_train_size.png"), dpi=150)
        plt.close()


def plot_roc_space(results: Dict[str, List[dict]], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(6, 6))
    # Background helpful lines
    xs = [i / 100 for i in range(0, 101, 5)]
    plt.plot(xs, xs, linestyle=":", color="gray", label="Random (AUC≈0.5)")
    for key, rows in results.items():
        fprs = [r["fpr"] for r in rows]
        tprs = [r["tpr"] for r in rows]
        sizes = [r["train_size"] for r in rows]
        plt.plot(fprs, tprs, marker="o", label=key)
        # Annotate first and last points
        if sizes:
            plt.annotate(f"ts={sizes[0]}", (fprs[0], tprs[0]))
            plt.annotate(f"ts={sizes[-1]}", (fprs[-1], tprs[-1]))
    plt.xlabel("FPR")
    plt.ylabel("TPR (Recall)")
    plt.title("Learning Trajectory in ROC Space")
    plt.xlim(-0.02, 1.02)
    plt.ylim(-0.02, 1.02)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_space.png"), dpi=150)
    plt.close()
