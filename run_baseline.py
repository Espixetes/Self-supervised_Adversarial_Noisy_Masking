import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from dataset import NoisyCIFAR10, get_train_transform, get_test_transform
from model import PreActResNet18
from train import run_training


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description="CE baseline on noisy CIFAR-10")
    p.add_argument("--noisy_labels", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.04)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_batches", type=int, default=0, help="smoke test: batches per epoch")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_set = NoisyCIFAR10(root=args.data_root, train=True,
                             transform=get_train_transform(),
                             noisy_labels_path=args.noisy_labels, download=True)
    test_set = CIFAR10(root=args.data_root, train=False,
                       transform=get_test_transform(), download=True)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                             num_workers=args.num_workers)

    model = PreActResNet18(num_classes=10).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[args.epochs // 2], gamma=0.1)

    run_training(model, train_loader, test_loader, optimizer, scheduler,
                 device, args.epochs, args.out_dir, args.max_batches)


if __name__ == "__main__":
    main()