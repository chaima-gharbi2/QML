from __future__ import annotations

import argparse
import os
import json
import numpy as np

from .datasets import NanoDatasetConfig, generate_nanoparticle_dataset, load_csv_two_class
from .experiments import RunConfig, evaluate_models_vs_train_size
from .plotting import plot_metrics_vs_train_size, plot_roc_space


def main():
    parser = argparse.ArgumentParser(description="Quantum vs Classical Kernel SVM on nanoparticle-like data")
    parser.add_argument("--mode", choices=["synthetic", "csv"], default="synthetic")
    parser.add_argument("--csv_path", type=str, default=None)
    parser.add_argument("--csv_label", type=str, default=None, help="Column name or index for labels")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--features", type=int, default=4)
    parser.add_argument("--class_ratio", type=float, default=0.5)
    parser.add_argument("--class_sep", type=float, default=1.2)
    parser.add_argument("--noise", type=float, default=0.15)
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ent_scale", type=float, default=1.0)
    parser.add_argument("--train_sizes", type=str, default="6,12,20,40,60,100,150")

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.mode == "synthetic":
        cfg = NanoDatasetConfig(
            num_samples=args.samples,
            num_features=args.features,
            class_ratio=args.class_ratio,
            seed=args.seed,
            class_sep=args.class_sep,
            noise=args.noise,
        )
        X, y = generate_nanoparticle_dataset(cfg)
    else:
        if args.csv_path is None or args.csv_label is None:
            raise SystemExit("--csv_path and --csv_label are required in csv mode")
        try:
            label_col = int(args.csv_label)
        except ValueError:
            label_col = args.csv_label
        X, y = load_csv_two_class(args.csv_path, label_col)

    train_sizes = [int(s) for s in args.train_sizes.split(",")]

    rcfg = RunConfig(train_sizes=train_sizes, ent_scale=args.ent_scale)
    results = evaluate_models_vs_train_size(X, y, rcfg)

    # Save metrics
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Plots
    plot_metrics_vs_train_size(results, args.out_dir)
    plot_roc_space(results, args.out_dir)

    print(f"Saved results to {args.out_dir}")


if __name__ == "__main__":
    main()
