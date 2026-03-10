import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def verify_gpu() -> None:
    print("torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("[FIX] Runtime -> Change runtime type -> GPU")


@torch.no_grad()
def extract_representations(model, dataloader, device) -> tuple:
    model.eval()
    reps_all, labels_all = [], []

    for xb, yb in dataloader:
        xb = xb.to(device, non_blocking=True)

        # ECGResNet exposes conv_representation()
        if hasattr(model, "conv_representation"):
            rep = model.conv_representation(xb)
        else:
            # ECGResNetTransfer: run frozen backbone manually
            with torch.no_grad():
                rep = model.first(xb)
                rep = model.blocks(rep)
                rep = model.gap(rep).squeeze(-1)

        reps_all.append(rep.cpu().numpy())
        labels_all.append(yb.numpy())

    return (np.concatenate(reps_all,  axis=0),
            np.concatenate(labels_all, axis=0))
