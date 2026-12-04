"""
Train the fabric pattern classifier.

Put your photos in one folder per class:
    data/plain/*.jpg
    data/striped/*.jpg
    data/checked/*.jpg
    data/floral/*.jpg
    data/embroidered/*.jpg

Then run:
    python train.py --data data --epochs 10

Results are saved in outputs/: the model, metrics, a confusion matrix and
a training curve.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from model import build_model, eval_transforms, save_checkpoint, train_transforms


def split_indices(targets, val_fraction, seed):
    """Stratified split: every class gets the same share of validation photos."""
    rng = random.Random(seed)
    by_class = {}
    for index, label in enumerate(targets):
        by_class.setdefault(label, []).append(index)

    train_idx, val_idx = [], []
    for indices in by_class.values():
        rng.shuffle(indices)
        n_val = max(1, round(len(indices) * val_fraction))
        val_idx += indices[:n_val]
        train_idx += indices[n_val:]
    return train_idx, val_idx


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, else evaluates."""
    training = optimizer is not None
    model.train(training)
    backbone_frozen = not any(p.requires_grad for p in model.features.parameters())
    if training and backbone_frozen:
        # A frozen backbone should stay exactly as pretrained, including its
        # BatchNorm statistics, so keep it in evaluation mode.
        model.features.eval()
    total_loss, correct, count = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            preds = outputs.argmax(dim=1)
            total_loss += loss.item() * len(labels)
            correct += (preds == labels).sum().item()
            count += len(labels)
            all_preds += preds.tolist()
            all_labels += labels.tolist()

    return total_loss / count, correct / count, all_preds, all_labels


def plot_curves(history, path):
    epochs = range(1, len(history["train_acc"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="validation")
    ax1.set_title("Loss (lower is better)")
    ax1.set_xlabel("epoch")
    ax1.legend()
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="validation")
    ax2.set_title("Accuracy (higher is better)")
    ax2.set_xlabel("epoch")
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def plot_confusion(labels, preds, classes, path):
    cm = confusion_matrix(labels, preds, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix (validation)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train the fabric pattern classifier.")
    parser.add_argument("--data", default="data", help="folder with one sub-folder per class")
    parser.add_argument("--out", default="outputs", help="where to save the model and charts")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--fine-tune", action="store_true",
                        help="also train the backbone (slower; try it once you have 100+ photos per class)")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="start from random weights (only for quick tests)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # The same photos are loaded twice: once with random augmentation (train)
    # and once without (validation). The split decides which copy is used.
    train_full = ImageFolder(args.data, transform=train_transforms())
    val_full = ImageFolder(args.data, transform=eval_transforms())
    classes = train_full.classes

    print(f"Device: {device}")
    print("Photos per class:")
    counts = Counter(train_full.targets)
    for i, name in enumerate(classes):
        print(f"  {name:12s} {counts[i]}")

    train_idx, val_idx = split_indices(train_full.targets, args.val_fraction, args.seed)
    train_loader = DataLoader(Subset(train_full, train_idx), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(val_full, val_idx), batch_size=args.batch_size)
    print(f"Training on {len(train_idx)} photos, validating on {len(val_idx)} photos\n")

    pretrained = not args.no_pretrained
    # Freeze the pretrained backbone unless fine-tuning. Random weights have
    # nothing worth keeping, so then the whole network is trained.
    freeze = pretrained and not args.fine_tune
    model = build_model(len(classes), pretrained=pretrained, freeze_backbone=freeze).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    # Fine-tuning pretrained layers needs a gentler learning rate.
    lr = args.lr / 10 if (pretrained and args.fine_tune) else args.lr
    optimizer = torch.optim.Adam(trainable, lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_preds, best_labels = -1.0, [], []

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc, preds, labels = run_epoch(model, val_loader, loss_fn, device)
        for key, value in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[key].append(value)
        print(f"Epoch {epoch:2d}/{args.epochs}  train acc {tr_acc:.0%}  val acc {va_acc:.0%}  val loss {va_loss:.3f}")

        if va_acc > best_acc:           # keep the best model, not just the last one
            best_acc, best_preds, best_labels = va_acc, preds, labels
            save_checkpoint(model, classes, out / "model.pt")

    plot_curves(history, out / "training_curve.png")
    plot_confusion(best_labels, best_preds, classes, out / "confusion_matrix.png")
    report = classification_report(best_labels, best_preds, labels=range(len(classes)),
                                   target_names=classes, output_dict=True, zero_division=0)
    metrics = {"best_val_accuracy": best_acc, "classes": classes,
               "train_photos": len(train_idx), "val_photos": len(val_idx),
               "per_class": {c: report[c] for c in classes}, "history": history}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nBest validation accuracy: {best_acc:.0%}")
    print(f"Saved model, metrics and charts to {out}/")


if __name__ == "__main__":
    main()
