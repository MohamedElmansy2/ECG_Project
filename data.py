import math
import os

import numpy as np
import scipy.signal as signal
import wfdb
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from config import AAMI_MAP


def dataset_is_present(dataset_dir: str, records: list) -> bool:
    for r in [records[0], records[len(records) // 2], records[-1]]:
        for ext in (".dat", ".hea", ".atr"):
            if not os.path.exists(os.path.join(dataset_dir, r + ext)):
                return False
    return True


def download_mitdb(dataset_dir: str) -> None:
    print(f"[INFO] Downloading MIT-BIH (mitdb) to: {dataset_dir}")
    wfdb.dl_database("mitdb", dl_dir=dataset_dir)
    print("[OK] Download finished.")


def ensure_dataset(config) -> None:
    os.makedirs(config.dataset_path, exist_ok=True)
    if not dataset_is_present(config.dataset_path, config.records):
        download_mitdb(config.dataset_path)
    else:
        print("[OK] Dataset already exists:", config.dataset_path)


def fast_resample(sig: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
    if orig_fs == target_fs:
        return sig.astype(np.float32)
    g = math.gcd(orig_fs, target_fs)
    return signal.resample_poly(
        sig.astype(np.float32), up=target_fs // g, down=orig_fs // g
    ).astype(np.float32)


def find_r_peaks(win_norm: np.ndarray, target_fs: int) -> np.ndarray:
    dx         = np.diff(win_norm)
    candidates = np.where((dx[:-1] > 0) & (dx[1:] <= 0))[0] + 1
    if len(candidates) == 0:
        return np.array([], dtype=int)

    r_peaks  = candidates[win_norm[candidates] >= 0.9]
    min_dist = int(0.25 * target_fs)

    if len(r_peaks) > 1:
        filtered = [int(r_peaks[0])]
        for pk in r_peaks[1:]:
            if int(pk) - filtered[-1] >= min_dist:
                filtered.append(int(pk))
        r_peaks = np.array(filtered, dtype=int)
    return r_peaks


def extract_beats_all_records(config) -> tuple:
    win_len = config.window_sec * config.target_fs
    classes = config.classes
    nclass  = len(classes)
    X_all, Y_all = [], []

    for rec in tqdm(config.records, desc="Extracting records"):
        rec_path = os.path.join(config.dataset_path, rec)
        try:
            record = wfdb.rdrecord(rec_path)
            ann    = wfdb.rdann(rec_path, "atr")
        except Exception as e:
            print(f"  Skip {rec}: {e}")
            continue

        # MIT-BIH stores Lead II as MLII — prefer MLII, fallback to II, then ch 0
        lead_names = [n.upper() for n in record.sig_name]
        if "MLII" in lead_names:
            ch = lead_names.index("MLII")
        elif "II" in lead_names:
            ch = lead_names.index("II")
        else:
            ch = 0

        orig_fs = int(record.fs)
        raw_sig = np.nan_to_num(record.p_signal[:, ch]).astype(np.float32)

        resampled  = fast_resample(raw_sig, orig_fs, config.target_fs)
        target_len = len(resampled)

        ann_samples = np.round(ann.sample * config.target_fs / orig_fs).astype(int)
        ann_symbols = np.array(ann.symbol)

        valid       = np.array([s in AAMI_MAP for s in ann_symbols])
        ann_samples = ann_samples[valid]
        ann_symbols = ann_symbols[valid]

        for start in range(0, target_len - win_len + 1, win_len):
            end = start + win_len
            win = resampled[start:end].copy()

            w_min, w_max = float(win.min()), float(win.max())
            if w_max == w_min:
                continue
            win = (win - w_min) / (w_max - w_min)

            r_peaks = find_r_peaks(win, config.target_fs)
            if len(r_peaks) < 2:
                continue

            T = float(np.median(np.diff(r_peaks)))
            T = float(np.clip(T,
                              config.target_fs * 60 / 200,
                              config.target_fs * 60 / 30))

            seg_len = int(round(1.2 * T))
            half    = seg_len // 2

            win_ann_idx = np.where(
                (ann_samples >= start) & (ann_samples < end)
            )[0]

            for ai in win_ann_idx:
                sym      = ann_symbols[ai]
                aami_cls = AAMI_MAP[sym]
                p        = int(ann_samples[ai]) - start

                p_start = max(0, p - half)
                p_end   = p_start + seg_len
                if p_end > win_len:
                    p_end   = win_len
                    p_start = max(0, p_end - seg_len)

                beat = win[p_start:p_end].copy()
                if len(beat) >= config.input_size:
                    beat = beat[:config.input_size]
                else:
                    beat = np.pad(beat, (0, config.input_size - len(beat)))

                label = np.zeros(nclass, dtype=np.float32)
                label[classes.index(aami_cls)] = 1.0

                X_all.append(beat.astype(np.float32))
                Y_all.append(label)

    return np.array(X_all, dtype=np.float32), np.array(Y_all, dtype=np.float32)


def split_train_test(X, Y, test_ratio=0.2, seed=42):
    rng    = np.random.RandomState(seed)
    labels = Y.argmax(axis=1)
    train_idx, test_idx = [], []
    for c in np.unique(labels):
        idx_c  = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        n_test = int(round(test_ratio * len(idx_c)))
        test_idx.extend(idx_c[:n_test].tolist())
        train_idx.extend(idx_c[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], Y[train_idx], X[test_idx], Y[test_idx]


def split_train_val(X_train, Y_train, val_ratio=0.1, seed=42):
    rng    = np.random.RandomState(seed)
    labels = Y_train.argmax(axis=1)
    tr_idx, va_idx = [], []
    for c in np.unique(labels):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        n_val = int(round(val_ratio * len(idx_c)))
        va_idx.extend(idx_c[:n_val].tolist())
        tr_idx.extend(idx_c[n_val:].tolist())
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    return X_train[tr_idx], Y_train[tr_idx], X_train[va_idx], Y_train[va_idx]


def make_balanced_test(X_test, Y_test, classes, per_class_target=819, seed=42):
    rng = np.random.RandomState(seed)
    y   = Y_test.argmax(axis=1)
    Xb, Yb, counts = [], [], {}
    for c in range(len(classes)):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            raise ValueError(f"Class {classes[c]} has 0 samples in test set!")
        chosen = (
            idx[rng.permutation(len(idx))[:per_class_target]]
            if len(idx) >= per_class_target
            else rng.choice(idx, size=per_class_target, replace=True)
        )
        counts[classes[c]] = int(len(chosen))
        Xb.append(X_test[chosen])
        Yb.append(Y_test[chosen])
    Xb = np.concatenate(Xb, axis=0)
    Yb = np.concatenate(Yb, axis=0)
    p  = rng.permutation(len(Xb))
    return Xb[p], Yb[p], counts


class ECGDataset(Dataset):
    def __init__(self, X: np.ndarray, Y_onehot: np.ndarray):
        # Add channel dim: (N, 300) -> (N, 1, 300)
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(Y_onehot.argmax(1), dtype=torch.long)

    def __len__(self):          return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


def get_dataloaders(config):
    ensure_dataset(config)

    print("Extracting beats …")
    X_all, Y_all = extract_beats_all_records(config)
    print(f"Total beats: {len(X_all)}")

    X_train, Y_train, X_test0, Y_test0 = split_train_test(
        X_all, Y_all, test_ratio=config.test_ratio, seed=config.seed
    )
    X_test, Y_test, test_counts = make_balanced_test(
        X_test0, Y_test0, config.classes,
        per_class_target=config.per_class_target, seed=config.seed
    )
    X_tr, Y_tr, X_val, Y_val = split_train_val(
        X_train, Y_train, val_ratio=config.val_ratio, seed=config.seed
    )

    print(f"Train: {len(X_tr)}  Val: {len(X_val)}  Test: {len(X_test)}")
    print("Test class counts (balanced):", test_counts)

    pin        = config.device == "cuda"
    persistent = config.num_workers > 0

    # ── Training loader: balanced vs. unbalanced ─────────────────────────
    if config.use_balancing:
        # Ablation2 baseline path: compute per-class weights and oversample
        # rare classes (S, F, Q) to match N frequency during training.
        y_tr     = Y_tr.argmax(1)
        counts_a = np.bincount(y_tr, minlength=len(config.classes))
        class_w  = 1.0 / np.maximum(counts_a, 1)
        sample_w = class_w[y_tr]
        sampler  = WeightedRandomSampler(
            torch.DoubleTensor(sample_w), num_samples=len(sample_w), replacement=True
        )
        train_loader = DataLoader(
            ECGDataset(X_tr, Y_tr),
            batch_size   = config.batch_size,
            sampler      = sampler,         # shuffle handled by sampler
            num_workers  = config.num_workers,
            pin_memory   = pin,
            persistent_workers = persistent,
        )
    else:
        # Ablation 2: NO balancing — plain random shuffle.
        # The loader sees the natural class distribution (N >> S,F,Q).
        train_loader = DataLoader(
            ECGDataset(X_tr, Y_tr),
            batch_size   = config.batch_size,
            shuffle      = True,
            num_workers  = config.num_workers,
            pin_memory   = pin,
            persistent_workers = persistent,
        )

    val_loader = DataLoader(
        ECGDataset(X_val, Y_val),
        batch_size  = config.batch_size,
        shuffle     = False,
        num_workers = config.num_workers,
        pin_memory  = pin,
        persistent_workers = persistent,
    )
    test_loader = DataLoader(
        ECGDataset(X_test, Y_test),
        batch_size  = config.batch_size,
        shuffle     = False,
        num_workers = config.num_workers,
        pin_memory  = pin,
        persistent_workers = persistent,
    )

    return train_loader, val_loader, test_loader
