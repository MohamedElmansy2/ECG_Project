from dataclasses import dataclass, field
from typing import List

@dataclass
class PTBConfig:
    name: str = "ptb_transfer"

    # Paths
    dataset_path:    str = "/Data/ptb-diagnostic-ecg-database-1.0.0/"
    pretrained_ckpt: str = "/Output/ecg_resnet_best_baseline.pt"
    out_dir:         str = "/Output/"

    # Signal processing
    input_size:  int = 300
    target_fs:   int = 125
    window_sec:  int = 10

    # Binary classification
    classes: List[str] = field(default_factory=lambda: ["Normal", "MI"])

    # Record-level 80/20 split
    test_ratio: float = 0.20
    seed:       int   = 42

    # Training — increased epochs to give head more time to converge
    batch_size:    int   = 128
    num_epochs:    int   = 50      # increased from 30
    learning_rate: float = 1e-3
    adam_betas:    tuple = (0.9, 0.999)
    lr_step_size:  int   = 10000
    lr_gamma:      float = 0.75

    # Hardware
    device:      str = "cuda"
    num_workers: int = 0


def get_ptb_config() -> PTBConfig:
    return PTBConfig()
