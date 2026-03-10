import os
import time
import argparse

import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from config import (
    MITBIH_PATH, PTB_PATH, OUT_DIR,
    ARRHYTHMIA_CLASSES, N_ARRHY, MI_CLASSES, N_MI,
    MITBIH_RECORDS, ABLATION_CONFIGS,
)
from data import (
    extract_beats_all_records, split_train_test, make_balanced_test,
    split_train_val, get_dataloaders, ECGDataset,
)
from data_ptb import get_ptb_records, extract_ptb_beats, stratified_split_binary
from model import ECGResNet, ECGResNetTransfer, create_model, create_transfer_model
from loss import get_loss_fn
from utils import set_seed, get_device


def train_model(model, tr_loader, val_loader, device, cfg):
    criterion = get_loss_fn()
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=cfg["lr"], betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg["lr_step_size"], gamma=cfg["lr_gamma"]
    )
    scaler   = GradScaler(enabled=(str(device) == "cuda"))
    epochs   = cfg["epochs"]
    save_path = os.path.join(OUT_DIR, cfg["arrhy_ckpt"])
    history  = {"tr_acc": [], "val_acc": []}
    best_val = -1.0

    print(f"\nTraining for {epochs} epochs on {device}")
    print(f"  batch_size   : {cfg['batch_size']}")
    print(f"  use_balancing: {cfg['use_balancing']}")
    print(f"  n_res_blocks : {cfg['n_res_blocks']}")
    print(f"  lr           : {cfg['lr']}  decay ×{cfg['lr_gamma']} every "
          f"{cfg['lr_step_size']} iters\n")

    for ep in range(1, epochs + 1):

        # ── Train ──
        model.train()
        tot_loss = correct = total = 0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(str(device) == "cuda")):
                logits = model(xb)
                loss   = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Paper schedule: LR step per optimizer iteration
            if cfg["lr_step_per"] == "iter":
                scheduler.step()

            bs        = xb.size(0)
            total    += bs
            tot_loss += loss.item() * bs
            correct  += (logits.argmax(1) == yb).sum().item()

        tr_acc = correct / total

        # Alternative schedule: per epoch (used in some ablations)
        if cfg["lr_step_per"] == "epoch":
            scheduler.step()

        # ── Validate ──
        model.eval()
        vc = vt = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                logits = model(xb)
                vt += xb.size(0)
                vc += (logits.argmax(1) == yb).sum().item()
        val_acc = vc / vt

        history["tr_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch [{ep:>2}/{epochs}] | Train: {tr_acc:.4f} | Val: {val_acc:.4f} "
              f"| LR: {optimizer.param_groups[0]['lr']:.6f}")

        if WANDB_AVAILABLE:
            wandb.log({"arrhy/epoch": ep,
                       "arrhy/train_acc": tr_acc,
                       "arrhy/val_acc":   val_acc,
                       "arrhy/lr":        optimizer.param_groups[0]["lr"]})

        if val_acc > best_val:
            best_val = val_acc
            torch.save({"model_state": model.state_dict(),
                        "best_val_acc": best_val,
                        "epoch": ep,
                        "config": cfg}, save_path)

    print(f"\nBest val acc: {best_val:.4f} | Saved → {save_path}")
    return save_path, history

def train_transfer(model, tr_loader, te_loader, device, cfg):
    criterion = get_loss_fn()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr"], betas=(0.9, 0.999)
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg["lr_step_size"], gamma=cfg["lr_gamma"]
    )
    scaler    = GradScaler(enabled=(str(device) == "cuda"))
    epochs    = cfg["epochs"]
    save_path = os.path.join(OUT_DIR, cfg["transfer_ckpt"])
    history   = {"tr_acc": [], "te_acc": []}
    best_acc  = -1.0

    print(f"\nTransfer training for {epochs} epochs …")
    for ep in range(1, epochs + 1):

        # ── Train ──
        model.train()
        correct = total = 0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(str(device) == "cuda")):
                logits = model(xb)
                loss   = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total   += xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()

        tr_acc = correct / total

        # ── Test ──
        model.eval()
        tc = tt = 0
        with torch.no_grad():
            for xb, yb in te_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                tt += xb.size(0)
                tc += (model(xb).argmax(1) == yb).sum().item()
        te_acc = tc / tt

        history["tr_acc"].append(tr_acc)
        history["te_acc"].append(te_acc)
        print(f"Epoch [{ep:>2}/{epochs}] | Train: {tr_acc:.4f} | Test: {te_acc:.4f}")

        if WANDB_AVAILABLE:
            wandb.log({"transfer/epoch":    ep,
                       "transfer/train_acc": tr_acc,
                       "transfer/test_acc":  te_acc,
                       "transfer/lr":        optimizer.param_groups[0]["lr"]})

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save({"model_state": model.state_dict(),
                        "best_acc": best_acc,
                        "config": cfg}, save_path)

    print(f"\nBest Test Acc: {best_acc:.4f}  (paper target: ~95.9%)")
    print(f"Saved → {save_path}")
    return save_path, history

def main(cfg: dict, config_name: str):
    set_seed(cfg["seed"])
    device = get_device("cuda")
    print(f"torch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | "
          f"device: {device}")
    torch.backends.cudnn.benchmark = True

    if WANDB_AVAILABLE:
        wandb.init(project="ecg-arrhythmia", name=config_name, config=cfg)

    os.makedirs(OUT_DIR, exist_ok=True)

    print("\n" + "="*55)
    print("MIT-BIH Beat Extraction")
    print("="*55)

    class _Cfg:
        dataset_path    = MITBIH_PATH
        records         = MITBIH_RECORDS
        input_size      = 300
        target_fs       = 125
        window_sec      = 10
        classes         = ARRHYTHMIA_CLASSES
        test_ratio      = cfg["test_ratio"]
        val_ratio       = cfg["val_ratio"]
        per_class_target= cfg["per_class_target"]
        seed            = cfg["seed"]
        batch_size      = cfg["batch_size"]
        use_balancing   = cfg["use_balancing"]
        device          = str(device)
        num_workers     = 0

    _cfg = _Cfg()

    print("Extracting beats from MIT-BIH …")
    t0 = time.time()
    X_all, Y_all = extract_beats_all_records(_cfg)
    print(f"Done in {time.time()-t0:.1f}s | Total beats: {len(X_all)}")

    X_train, Y_train, X_test0, Y_test0 = split_train_test(
        X_all, Y_all, test_ratio=_cfg.test_ratio, seed=_cfg.seed
    )
    X_test, Y_test, test_counts = make_balanced_test(
        X_test0, Y_test0, _cfg.classes,
        per_class_target=_cfg.per_class_target, seed=_cfg.seed
    )
    X_tr, Y_tr, X_val, Y_val = split_train_val(
        X_train, Y_train, val_ratio=_cfg.val_ratio, seed=_cfg.seed
    )
    print(f"Final: Train={len(X_tr)} | Val={len(X_val)} | Test={len(X_test)}")
    print("Test class counts:", test_counts)

    np.save(os.path.join(OUT_DIR, "X_test_arrhy.npy"), X_test)
    np.save(os.path.join(OUT_DIR, "Y_test_arrhy.npy"), Y_test)

    tr_loader, val_loader, test_loader = get_dataloaders(_cfg)
    print("\n" + "="*55)
    print("Training Arrhythmia Classifier (MIT-BIH)")
    print("="*55)

    arrhy_model = create_model(cfg).to(device)
    print(f"Residual blocks : {cfg['n_res_blocks']}")
    print(f"Parameters      : {sum(p.numel() for p in arrhy_model.parameters()):,}")

    arrhy_ckpt_path, arrhy_history = train_model(
        arrhy_model, tr_loader, val_loader, device=device, cfg=cfg
    )
    np.save(os.path.join(OUT_DIR, f"arrhy_history_{config_name}.npy"), arrhy_history)

    print("\n" + "="*55)
    print("PTB Beat Extraction")
    print("="*55)

    ptb_records = get_ptb_records(PTB_PATH)
    print(f"Found {len(ptb_records)} PTB records")

    X_ptb, y_ptb = extract_ptb_beats(ptb_records)
    print(f"PTB beats: {len(X_ptb)}  (Normal={(y_ptb==0).sum()}, MI={(y_ptb==1).sum()})")

    X_ptb_tr, y_ptb_tr, X_ptb_te, y_ptb_te = stratified_split_binary(
        X_ptb, y_ptb, test_ratio=0.2, seed=42
    )

    def to_onehot(y, n):
        oh = np.zeros((len(y), n), dtype=np.float32)
        oh[np.arange(len(y)), y] = 1.0
        return oh

    from torch.utils.data import DataLoader as DL
    ptb_tr_ds = ECGDataset(X_ptb_tr, to_onehot(y_ptb_tr, N_MI))
    ptb_te_ds = ECGDataset(X_ptb_te, to_onehot(y_ptb_te, N_MI))
    ptb_tr_loader = DL(ptb_tr_ds, batch_size=cfg["batch_size"], shuffle=True,  num_workers=0)
    ptb_te_loader = DL(ptb_te_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

    np.save(os.path.join(OUT_DIR, "X_ptb_te.npy"),    X_ptb_te)
    np.save(os.path.join(OUT_DIR, "Y_ptb_te_oh.npy"), to_onehot(y_ptb_te, N_MI))

    print("\n" + "="*55)
    print("Transfer Learning (PTB MI Classification)")
    print("="*55)

    ckpt = torch.load(arrhy_ckpt_path, map_location=device)
    arrhy_model.load_state_dict(ckpt["model_state"])

    transfer_model = create_transfer_model(arrhy_model, num_classes=N_MI).to(device)
    trainable = sum(p.numel() for p in transfer_model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in transfer_model.parameters())
    print(f"Trainable: {trainable:,} / {total_p:,}  ({100*trainable/total_p:.1f}%)")

    transfer_ckpt_path, transfer_history = train_transfer(
        transfer_model, ptb_tr_loader, ptb_te_loader, device=device, cfg=cfg
    )
    np.save(os.path.join(OUT_DIR, f"transfer_history_{config_name}.npy"), transfer_history)

    a_data = torch.load(arrhy_ckpt_path,    map_location="cpu")
    t_data = torch.load(transfer_ckpt_path, map_location="cpu")

    print("\n" + "="*55)
    print(f"  Results — {config_name}")
    print("="*55)
    print(f"  Arrhythmia (MIT-BIH) best val acc : {a_data['best_val_acc']*100:.2f}%  (paper: 93.4%)")
    print(f"  MI transfer (PTB)   best test acc : {t_data['best_acc']*100:.2f}%  (paper: 95.9%)")
    print("="*55)
    print(f"\nAll outputs saved to: {OUT_DIR}")

    if WANDB_AVAILABLE:
        wandb.log({"final/arrhy_val_acc": a_data["best_val_acc"],
                   "final/mi_test_acc":   t_data["best_acc"]})
        wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECG Classification — Paper Reproduction + Ablations")
    parser.add_argument(
        "--config",
        choices=list(ABLATION_CONFIGS.keys()),
        default="baseline",
        help=(
            "Config to run:\n"
            "  baseline  — paper default (5 blocks, balanced, bs=128)\n"
            "  ablation1 — reduced batch size (bs=32)\n"
            "  ablation2 — no class balancing\n"
            "  ablation3 — 3 residual blocks instead of 5"
        )
    )
    args = parser.parse_args()

    cfg = ABLATION_CONFIGS[args.config]
    print(f"\nRunning config: '{args.config}'")
    print(f"  batch_size   : {cfg['batch_size']}")
    print(f"  use_balancing: {cfg['use_balancing']}")
    print(f"  n_res_blocks : {cfg['n_res_blocks']}")
    print(f"  epochs       : {cfg['epochs']}\n")

    main(cfg, config_name=args.config)
