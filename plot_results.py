import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import noise
from gmm import get_clean_probability


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", type=Path, required=True)
    p.add_argument("--noisy_labels", type=Path, required=True)
    p.add_argument("--which", choices=["best", "last"], default="best")
    args = p.parse_args()

    with open(args.run_dir / "log.csv") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]

    def col(name):
        return [float(r[name]) for r in rows]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, col("test_acc"), label="test accuracy (clean labels)")
    plt.plot(epochs, col("train_acc_noisy_labels"), label="train accuracy (noisy labels)")
    plt.plot(epochs, col("memorization"), label="memorized corrupted samples")
    plt.plot(epochs, col("clean_sample_acc"), label="accuracy on clean-labeled samples")
    plt.xlabel("epoch"); plt.ylabel("%"); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(args.run_dir / "memorization_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    losses = np.load(args.run_dir / f"losses_{args.which}.npy")
    is_noisy = noise.load_noisy_labels(args.noisy_labels)["is_noisy"]
    g = get_clean_probability(losses)
    print(f"mean G_i, clean samples:     {g[~is_noisy].mean():.3f}")
    print(f"mean G_i, corrupted samples: {g[is_noisy].mean():.3f}")

    plt.figure(figsize=(8, 5))
    plt.hist(losses[~is_noisy], bins=60, alpha=0.6, label="clean labels")
    plt.hist(losses[is_noisy], bins=60, alpha=0.6, label="corrupted labels")
    plt.xlabel("per-sample CE loss"); plt.ylabel("count"); plt.legend()
    plt.savefig(args.run_dir / "loss_histogram.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()