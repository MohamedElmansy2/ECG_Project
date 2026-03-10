import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import torch

from config import get_config
from data import get_dataloaders
from loss import get_loss_fn
from metrics import compute_metrics, full_report, get_confusion_matrix
from model import create_model
from utils import get_device, set_seed


@torch.no_grad()
def evaluate(model, dataloader, criterion, device) -> dict:
    model.eval()
    total_loss, total_acc, n_batches = 0.0, 0.0, 0
    for xb, yb in dataloader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item()
        total_acc  += compute_metrics(logits, yb)["accuracy"]
        n_batches  += 1
    return {"loss": total_loss / n_batches, "accuracy": total_acc / n_batches}


@torch.no_grad()
def collect_predictions(model, dataloader, device):
    model.eval()
    y_true, y_pred = [], []
    for xb, yb in dataloader:
        xb    = xb.to(device)
        preds = model(xb).argmax(1).cpu().numpy()
        y_true.extend(yb.numpy())
        y_pred.extend(preds)
    return np.array(y_true), np.array(y_pred)


def plot_confusion_matrix(y_true, y_pred, class_names,
                           title="Confusion Matrix",
                           cmap="Blues", save_path=None):
    
    cm       = get_confusion_matrix(y_true, y_pred, len(class_names))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = cm.astype(np.float32) / np.maximum(row_sums, 1)

    ytick_labels = [
        f"{c}\n({row_sums[i, 0]:.0f})" for i, c in enumerate(class_names)
    ]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=cmap, vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(ytick_labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            v     = cm_norm[i, j]
            color = "white" if v > 0.5 else "black"
            ax.text(j, i, f"{v:.2f}" if v > 0 else "0.0",
                    ha="center", va="center", color=color, fontsize=11)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Confusion matrix saved to {save_path}")
    plt.show()

    print("\nClassification report:")
    full_report(y_true, y_pred, class_names)


def plot_training_history(history: dict, title: str = "Training History"):
    plt.figure(figsize=(8, 4))
    plt.plot(history["tr_acc"], label="Train Acc")
    val_key = "val_acc" if "val_acc" in history else "te_acc"
    plt.plot(history[val_key], label="Val/Test Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Evaluate ECG ResNet checkpoint")
    parser.add_argument("--config",     type=str, required=True,
                        choices=["baseline", "ablation1", "ablation2", "ablation3"])
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to .pt checkpoint saved by train.py")
    parser.add_argument("--cmap",       type=str, default="Blues",
                        help="Matplotlib colormap for confusion matrix")
    args = parser.parse_args()

    config = get_config(args.config)
    set_seed(config.seed)
    device = get_device(config.device)

    _, _, test_loader = get_dataloaders(config)
    model = create_model(config).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint (val_acc={ckpt.get('best_val_acc', 0):.4f})")

    criterion = get_loss_fn()
    results   = evaluate(model, test_loader, criterion, device)
    print(f"\nTest Loss:     {results['loss']:.4f}")
    print(f"Test Accuracy: {results['accuracy']:.4f}")

    y_true, y_pred = collect_predictions(model, test_loader, device)
    save_path = os.path.join(config.out_dir, f"confusion_matrix_{config.name}.png")
    plot_confusion_matrix(y_true, y_pred, config.classes,
                          title="Arrhythmia Confusion Matrix",
                          cmap=args.cmap, save_path=save_path)

    # Plot training history if saved in checkpoint
    if "history" in ckpt:
        plot_training_history(ckpt["history"], "Arrhythmia Classifier — Training")


if __name__ == "__main__":
    main()
