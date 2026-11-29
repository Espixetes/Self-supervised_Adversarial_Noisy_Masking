import argparse

from torchvision import datasets

from pathlib import Path
import numpy as np

import noise

#TAU = 0.2
#SEED = 42
#SAVE_DIR = Path("results/noisy_labels")
#BATCH_SIZE = 128
NUM_CLASSES = 10



def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate and save symmetric label noise for CIFAR-10"
    )
    parser.add_argument(
        "--tau",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("results/noisy_labels"),
    )

    parser.add_argument(
        "--data_root",
        type=str,
        default="./data",
    )

    return parser.parse_args()

def main():

    args = parse_args()


    train_dataset = datasets.CIFAR10(
        root=args.data_root,
        train=True,
        download=True,
    )


    clean_labels = np.array(
        train_dataset.targets,
        dtype=np.int64
    )

    path = noise.generate_and_save_noisy_labels(
        clean_labels=clean_labels,
        tau= args.tau,
        seed= args.seed,
        num_classes= NUM_CLASSES,
        save_dir = Path(args.out_dir),
    )

    data = noise.load_noisy_labels(path)

    actual_noise_rate = data["is_noisy"].mean()

    print(f"Saved file: {path}")
    print(f"Noise rate requested: {args.tau:.4f}")
    print(f"Noise rate actual:    {actual_noise_rate:.4f}")
    
    



if __name__ == "__main__":
    main()

