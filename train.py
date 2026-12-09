import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FIELDS = ["epoch", "lr", "train_loss", "train_acc_noisy_labels", "memorization",
          "recovered", "clean_sample_acc", "test_loss", "test_acc", "seconds"]


def train_one_epoch(model, train_loader, optimizer, device, num_samples, max_batches=0):
    criterion = nn.CrossEntropyLoss(reduction="none")
    model.train()

    per_sample_loss = np.zeros(num_samples, dtype=np.float32)
    loss_sum = 0.0
    n_total = n_correct = 0
    n_noisy = n_memorized = n_recovered = 0
    n_clean = n_clean_correct = 0

    for step, (images, labels, indices, clean_labels, is_noisy) in enumerate(train_loader):
        if max_batches and step >= max_batches:
            break
        images = images.to(device)
        labels = labels.to(device)
        clean_labels = clean_labels.to(device)
        is_noisy = is_noisy.to(device)

        optimizer.zero_grad()
        logits, _ = model(images)
        losses = criterion(logits, labels)
        losses.mean().backward()
        optimizer.step()

        per_sample_loss[indices.numpy()] = losses.detach().cpu().numpy()

        predictions = logits.argmax(dim=1)
        hit_noisy_label = predictions == labels
        hit_true_label = predictions == clean_labels
        clean_mask = ~is_noisy

        loss_sum += losses.sum().item()
        n_total += labels.size(0)
        n_correct += hit_noisy_label.sum().item()
        n_noisy += is_noisy.sum().item()
        n_memorized += (hit_noisy_label & is_noisy).sum().item()   # predicted the WRONG label
        n_recovered += (hit_true_label & is_noisy).sum().item()    # predicted the TRUE label
        n_clean += clean_mask.sum().item()
        n_clean_correct += (hit_noisy_label & clean_mask).sum().item()

    metrics = {
        "train_loss": loss_sum / max(n_total, 1),
        "train_acc_noisy_labels": 100.0 * n_correct / max(n_total, 1),
        "memorization": 100.0 * n_memorized / max(n_noisy, 1),
        "recovered": 100.0 * n_recovered / max(n_noisy, 1),
        "clean_sample_acc": 100.0 * n_clean_correct / max(n_clean, 1),
    }
    return metrics, per_sample_loss


def evaluate(model, test_loader, device):
    criterion = nn.CrossEntropyLoss()
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits, _ = model(images)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, 100.0 * correct / total


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_acc):
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_acc": best_acc,
    }, path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["best_acc"]


def run_training(model, train_loader, test_loader, optimizer, scheduler,
                 device, num_epochs, out_dir, max_batches=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.csv"
    last_path = out_dir / "last.pth"
    best_path = out_dir / "best.pth"
    num_samples = len(train_loader.dataset)

    start_epoch, best_acc = 0, 0.0
    if last_path.exists():
        start_epoch, best_acc = load_checkpoint(last_path, model, optimizer, scheduler, device)
        print(f"Resuming from epoch {start_epoch}")

    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    for epoch in range(start_epoch, num_epochs):
        started = time.time()
        lr = optimizer.param_groups[0]["lr"]

        metrics, losses = train_one_epoch(model, train_loader, optimizer, device,
                                          num_samples, max_batches)
        test_loss, test_acc = evaluate(model, test_loader, device)
        scheduler.step()

        row = {"epoch": epoch + 1, "lr": lr, **metrics,
               "test_loss": test_loss, "test_acc": test_acc,
               "seconds": time.time() - started}
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)

        np.save(out_dir / "losses_last.npy", losses)
        if test_acc > best_acc:
            best_acc = test_acc
            np.save(out_dir / "losses_best.npy", losses)
            torch.save(model.state_dict(), best_path)

        save_checkpoint(last_path, model, optimizer, scheduler, epoch + 1, best_acc)
        print(f"epoch {epoch + 1}/{num_epochs} | test {test_acc:.2f} | "
              f"train(noisy labels) {metrics['train_acc_noisy_labels']:.2f} | "
              f"memorized {metrics['memorization']:.2f} | {row['seconds']:.0f}s")


