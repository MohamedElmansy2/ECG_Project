import argparse
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from config_ptb import get_ptb_config
from data_ptb import get_ptb_dataloaders
from evaluate import collect_predictions, plot_confusion_matrix
from model import ECGResNet, create_transfer_model
from utils import get_device, set_seed, verify_gpu

def train_epoch(model, loader, criterion, optimizer, scheduler,
                scaler, device) -> dict:
    model.train()
    correct = total = 0
    total_loss = 0.0

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=str(device).split(":")[0],
                      enabled=str(device).startswith("cuda")):
            logits = model(xb)
            loss   = criterion(logits, yb)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()   # per-iteration, matches paper

        bs          = xb.size(0)
        total      += bs
        total_loss += loss.detach().item() * bs
        correct    += (logits.argmax(1) == yb).sum().item()

    return {"loss": total_loss / total, "accuracy": correct / total}


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device) -> dict:
    model.eval()
    correct = total = 0
    total_loss = 0.0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits      = model(xb)
        total_loss += criterion(logits, yb).item() * xb.size(0)
        total      += xb.size(0)
        correct    += (logits.argmax(1) == yb).sum().item()
    return {"loss": total_loss / total, "accuracy": correct / total}


def train_transfer(config) -> str:
    os.makedirs(config.out_dir, exist_ok=True)
    verify_gpu()
    set_seed(config.seed)
    device = get_device(config.device)

    if WANDB_AVAILABLE:
        wandb.init(
            project="ecg-arrhythmia",
            name=config.name,
            config={
                "pretrained":    config.pretrained_ckpt,
                "epochs":        config.num_epochs,
                "lr":            config.learning_rate,
                "batch_size":    config.batch_size,
                "classes":       config.classes,
            },
        )

    # ── Data ────────────────────────────────────────────────────────────────
    print("\n[PTB] Building dataloaders...")
    train_loader, test_loader = get_ptb_dataloaders(config)

    # ── Load pretrained backbone ─────────────────────────────────────────────
    print(f"\n[Transfer] Loading pretrained backbone: {config.pretrained_ckpt}")
    base_model = ECGResNet(in_channels=1, num_classes=5)
    ckpt       = torch.load(config.pretrained_ckpt, map_location=device)
    base_model.load_state_dict(ckpt.get("model_state", ckpt))
    if "best_val_acc" in ckpt:
        print(f"           MIT-BIH val acc = {ckpt['best_val_acc']:.4f}")

    # ── Build transfer model (backbone frozen, new head trainable) ───────────
    model = create_transfer_model(base_model, num_classes=len(config.classes))
    model = model.to(device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total     = sum(p.numel() for p in model.parameters())
    print(f"[Transfer] Trainable: {n_trainable:,} / {n_total:,} params "
          f"({100*n_trainable/n_total:.1f}%)")
    print("           (Only the new FC head is trained — backbone frozen)\n")

    # ── Loss / optimiser / scheduler ────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        betas=config.adam_betas,
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma
    )
    scaler = GradScaler(
        device=str(device).split(":")[0],
        enabled=str(device).startswith("cuda"),
    )

    print(f"Training for {config.num_epochs} epochs on {device}")
    print(f"Adam lr={config.learning_rate}, betas={config.adam_betas} | "
          f"LR x{config.lr_gamma} every {config.lr_step_size} iters\n")

    best_acc  = -1.0
    save_path = os.path.join(config.out_dir, "transfer_best.pt")
    history   = {"tr_acc": [], "te_acc": []}
    t0        = time.time()

    for ep in range(1, config.num_epochs + 1):
        train_m = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device
        )
        test_m = evaluate_loader(model, test_loader, criterion, device)

        history["tr_acc"].append(train_m["accuracy"])
        history["te_acc"].append(test_m["accuracy"])

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{ep:>2}/{config.num_epochs}] | "
              f"Train: {train_m['accuracy']:.4f} | "
              f"Test: {test_m['accuracy']:.4f} | "
              f"LR: {lr_now:.6f}")

        if WANDB_AVAILABLE:
            wandb.log({
                "epoch":     ep,
                "train/acc": train_m["accuracy"],
                "train/loss": train_m["loss"],
                "test/acc":  test_m["accuracy"],
                "test/loss": test_m["loss"],
                "lr":        lr_now,
            })

        if test_m["accuracy"] > best_acc:
            best_acc = test_m["accuracy"]
            torch.save({
                "model_state": model.state_dict(),
                "best_acc":    best_acc,
                "epoch":       ep,
                "classes":     config.classes,
                "input_size":  config.input_size,
                "target_fs":   config.target_fs,
                "history":     history,
            }, save_path)

    elapsed = time.time() - t0
    print(f"\nTraining done in {elapsed/60:.1f} min")
    print(f"Best Test Acc: {best_acc:.4f}  (paper target: ~95.9%)")
    print(f"Checkpoint   : {save_path}")

    # ── Final evaluation ────────────────────────────────────────────────────
    best_state = torch.load(save_path, map_location=device)["model_state"]
    model.load_state_dict(best_state)

    y_true, y_pred = collect_predictions(model, test_loader, device)
    cm_path = os.path.join(config.out_dir, f"confusion_matrix_{config.name}.png")
    plot_confusion_matrix(
        y_true, y_pred, config.classes,
        title="MI Classification Confusion Matrix",
        cmap="Blues",
        save_path=cm_path,
    )

    if WANDB_AVAILABLE:
        wandb.log({"test/final_acc": best_acc})
        wandb.finish()

    return save_path, history


def main():
    parser = argparse.ArgumentParser(
        description="Transfer learning: MIT-BIH backbone -> PTB MI detection"
    )
    parser.add_argument("--pretrained", type=str, default=None,
                        help="Path to pretrained MIT-BIH .pt checkpoint")
    parser.add_argument("--ptb_path",   type=str, default=None,
                        help="Path to PTB dataset root directory")
    parser.add_argument("--out_dir",    type=str, default=None,
                        help="Output directory for checkpoints and plots")
    args = parser.parse_args()

    config = get_ptb_config()
    if args.pretrained: config.pretrained_ckpt = args.pretrained
    if args.ptb_path:   config.dataset_path    = args.ptb_path
    if args.out_dir:    config.out_dir         = args.out_dir

    train_transfer(config)


if __name__ == "__main__":
    main()
