import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import torch

from config import get_config
from config_ptb import get_ptb_config
from data import get_dataloaders
from data_ptb import get_ptb_dataloaders
from model import ECGResNet, ECGResNetTransfer, create_transfer_model
from utils import get_device, set_seed, extract_representations



def _subsample(reps, labels, n_samples, n_classes, seed=42):
    """Balanced subsample: n_samples // n_classes per class."""
    if len(reps) <= n_samples:
        return reps, labels
    rng     = np.random.RandomState(seed)
    per_cls = n_samples // n_classes
    idx_all = []
    for c in range(n_classes):
        idx_c  = np.where(labels == c)[0]
        chosen = rng.choice(idx_c, size=min(per_cls, len(idx_c)), replace=False)
        idx_all.extend(chosen.tolist())
    rng.shuffle(idx_all)
    return reps[idx_all], labels[idx_all]


def run_tsne(reps, perplexity=40, random_state=42):
    """Run openTSNE and return 2-d coordinates."""
    try:
        from openTSNE import TSNE
    except ImportError:
        raise ImportError(
            "openTSNE is required for t-SNE visualisation.\n"
            "Install with: pip install openTSNE"
        )
    print(f"  Running t-SNE on {len(reps)} points (dim={reps.shape[1]}) ...")
    tsne   = TSNE(n_components=2, perplexity=perplexity,
                  metric="euclidean", n_jobs=1,
                  random_state=random_state, verbose=True)
    coords = tsne.fit(reps.astype(np.float32))
    print("  t-SNE done.")
    return coords

def plot_tsne_panel(ax, coords, labels, class_names, title, colors=None):
    n_classes = len(class_names)
    if colors is None:
        colors = plt.cm.tab10(np.linspace(0, 0.9, n_classes))
    for c, (cname, color) in enumerate(zip(class_names, colors)):
        mask = labels == c
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=cname, color=color, s=8, alpha=0.7, linewidths=0)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.legend(markerscale=3, fontsize=10, loc="best")
    ax.grid(True, alpha=0.2)


def plot_paper_fig4(arrhy_ckpt: str, transfer_ckpt: str,
                    n_samples: int = 3000, perplexity: int = 40,
                    save_path: str = None, device_name: str = "cuda"):
    """
    Reproduce paper Fig. 4:
      (a) MIT-BIH arrhythmia 5-class t-SNE
      (b) PTB MI binary t-SNE via transfer learning
    """
    device = get_device(device_name)

    # ── (a) MIT-BIH arrhythmia representations ──────────────────────────
    print("\n[Fig 4a] Extracting MIT-BIH arrhythmia representations...")
    arrhy_config = get_config("baseline")
    set_seed(arrhy_config.seed)

    _, _, test_loader = get_dataloaders(arrhy_config)

    arrhy_model = ECGResNet(in_channels=1, num_classes=5).to(device)
    ckpt        = torch.load(arrhy_ckpt, map_location=device)
    arrhy_model.load_state_dict(ckpt.get("model_state", ckpt))

    reps_a, labels_a = extract_representations(arrhy_model, test_loader, device)
    reps_a, labels_a = _subsample(reps_a, labels_a, n_samples,
                                   len(arrhy_config.classes))
    print(f"  Subsampled to {len(reps_a)} points")
    coords_a = run_tsne(reps_a, perplexity=perplexity)

    # ── (b) PTB MI representations via transfer ──────────────────────────
    print("\n[Fig 4b] Extracting PTB MI representations...")
    ptb_config = get_ptb_config()
    set_seed(ptb_config.seed)

    _, test_loader_ptb = get_ptb_dataloaders(ptb_config)

    # Rebuild transfer model and load weights
    transfer_model = create_transfer_model(arrhy_model,
                                           num_classes=len(ptb_config.classes))
    transfer_model = transfer_model.to(device)
    t_ckpt         = torch.load(transfer_ckpt, map_location=device)
    transfer_model.load_state_dict(t_ckpt.get("model_state", t_ckpt))

    reps_b, labels_b = extract_representations(transfer_model, test_loader_ptb, device)
    reps_b, labels_b = _subsample(reps_b, labels_b, n_samples,
                                   len(ptb_config.classes))
    print(f"  Subsampled to {len(reps_b)} points")
    coords_b = run_tsne(reps_b, perplexity=perplexity)

    # ── Plot side by side ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    plot_tsne_panel(
        axes[0], coords_a, labels_a,
        class_names=arrhy_config.classes,
        title="(a) MIT-BIH Arrhythmia",
        colors=plt.cm.tab10(np.linspace(0, 0.9, len(arrhy_config.classes))),
    )
    plot_tsne_panel(
        axes[1], coords_b, labels_b,
        class_names=ptb_config.classes,
        title="(b) PTB MI via Transfer",
        colors=["#2196F3", "#FF5722"],
    )

    plt.suptitle("t-SNE of Learned ECG Representations (paper Fig. 4)",
                 fontsize=14, y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\nFig. 4 saved to: {save_path}")
    plt.show()

def main():
    parser = argparse.ArgumentParser(
        description="Reproduce paper Fig. 4 — t-SNE of ECG representations"
    )
    parser.add_argument("--arrhy_ckpt",    type=str, required=True,
                        help="Path to MIT-BIH arrhythmia checkpoint (.pt)")
    parser.add_argument("--transfer_ckpt", type=str, required=True,
                        help="Path to PTB transfer learning checkpoint (.pt)")
    parser.add_argument("--n_samples",     type=int, default=3000,
                        help="Points per plot (default: 3000)")
    parser.add_argument("--perplexity",    type=int, default=40)
    parser.add_argument("--save_path",     type=str, default=None,
                        help="Optional path to save the figure (.png)")
    parser.add_argument("--device",        type=str, default="cuda")
    args = parser.parse_args()

    plot_paper_fig4(
        arrhy_ckpt    = args.arrhy_ckpt,
        transfer_ckpt = args.transfer_ckpt,
        n_samples     = args.n_samples,
        perplexity    = args.perplexity,
        save_path     = args.save_path,
        device_name   = args.device,
    )


if __name__ == "__main__":
    main()
