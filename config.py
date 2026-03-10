from dataclasses import dataclass, field
from typing import List


AAMI_MAP = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q',
}

MITBIH_PATH = "/Data/mit-bih-arrhythmia-database-1.0.0/"
PTB_PATH    = "/Data/ptb-diagnostic-ecg-database-1.0.0/"
OUT_DIR     = "/Output/"

MITBIH_RECORDS = [
    '100','101','102','103','104','105','106','107','108','109',
    '111','112','113','114','115','116','117','118','119','121',
    '122','123','124','200','201','202','203','205','207','208',
    '209','210','212','213','214','215','217','219','220','221',
    '222','223','228','230','231','232','233','234'
]

ARRHYTHMIA_CLASSES = ['N', 'S', 'V', 'F', 'Q']
N_ARRHY            = len(ARRHYTHMIA_CLASSES)

MI_CLASSES = ['Normal', 'MI']
N_MI       = len(MI_CLASSES)


_BASE = dict(
    # Data splits
    test_ratio       = 0.20,
    val_ratio        = 0.10,
    per_class_target = 819,
    seed             = 42,

    # Training
    batch_size    = 128,        
    epochs        = 50,
    lr            = 1e-3,
    lr_step_size  = 10_000,     
    lr_gamma      = 0.75,
    lr_step_per   = "iter",     

    # Architecture
    n_res_blocks  = 5,          
    use_balancing = True,     

    # Checkpoint names
    arrhy_ckpt    = "ecg_resnet_best_baseline.pt",
    transfer_ckpt = "ecg_transfer_best_baseline.pt",
)

_ABL1 = {**_BASE,
    "batch_size":    32,
    "arrhy_ckpt":    "ecg_resnet_best_ablation1.pt",
    "transfer_ckpt": "ecg_transfer_best_ablation1.pt",
}

_ABL2 = {**_BASE,
    "use_balancing": False,
    "arrhy_ckpt":    "ecg_resnet_best_ablation2.pt",
    "transfer_ckpt": "ecg_transfer_best_ablation2.pt",
}

_ABL3 = {**_BASE,
    "n_res_blocks":  3,
    "arrhy_ckpt":    "ecg_resnet_best_ablation3.pt",
    "transfer_ckpt": "ecg_transfer_best_ablation3.pt",
}

ABLATION_CONFIGS = {
    "baseline":  _BASE,
    "ablation1": _ABL1,   # reduced batch size
    "ablation2": _ABL2,   # no balancing
    "ablation3": _ABL3,   # 3 res blocks
}
