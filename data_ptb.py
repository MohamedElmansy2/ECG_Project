import math
import os

import numpy as np
import scipy.signal as signal
import wfdb
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


_MI_KEYWORDS     = ["myocardial infarction"]
_NORMAL_KEYWORDS = ["healthy control", "healthy"]


def get_ptb_records(dataset_path: str) -> list:
    records = []
    patient_dirs = sorted([
        d for d in os.listdir(dataset_path)
        if d.startswith("patient") and
        os.path.isdir(os.path.join(dataset_path, d))
    ])
    if not patient_dirs:
        raise FileNotFoundError(
            f"No 'patientXXX' subdirectories found in: {dataset_path}"
        )
    for pdir in patient_dirs:
        ppath = os.path.join(dataset_path, pdir)
        for fname in os.listdir(ppath):
            if not fname.endswith(".hea"):
                continue
            rec_path = os.path.join(ppath, fname[:-4])
            try:
                hdr      = wfdb.rdheader(rec_path)
                comments = " ".join(hdr.comments).lower()
                if any(kw in comments for kw in _MI_KEYWORDS):
                    label = 1
                elif any(kw in comments for kw in _NORMAL_KEYWORDS):
                    label = 0
                else:
                    continue
                records.append((rec_path, label))
            except Exception:
                continue

    mi_n = sum(1 for _, l in records if l == 1)
    hc_n = sum(1 for _, l in records if l == 0)
    print(f"[PTB] Found {len(records)} records: MI={mi_n}, Normal={hc_n}")
    return records


def _resample(sig, orig_fs, target_fs):
    if orig_fs == target_fs:
        return sig.astype(np.float32)
    g = math.gcd(orig_fs, target_fs)
    return signal.resample_poly(
        sig.astype(np.float32), up=target_fs // g, down=orig_fs // g
    ).astype(np.float32)


def _find_r_peaks(win_norm, target_fs):
    dx         = np.diff(win_norm)
    candidates = np.where((dx[:-1] > 0) & (dx[1:] <= 0))[0] + 1
    if len(candidates) == 0:
        return np.array([], dtype=int)

    min_dist = int(0.25 * target_fs)
    r_peaks  = np.array([], dtype=int)

    for threshold in [0.9, 0.7, 0.5]:
        r_peaks = candidates[win_norm[candidates] >= threshold]
        if len(r_peaks) >= 2:
            break

    if len(r_peaks) > 1:
        filtered = [int(r_peaks[0])]
        for pk in r_peaks[1:]:
            if int(pk) - filtered[-1] >= min_dist:
                filtered.append(int(pk))
        r_peaks = np.array(filtered, dtype=int)

    return r_peaks


def _extract_beat(win_norm, center, T, input_size):
    seg_len = int(round(1.2 * T))
    half    = seg_len // 2
    p_start = max(0, center - half)
    p_end   = p_start + seg_len
    if p_end > len(win_norm):
        p_end   = len(win_norm)
        p_start = max(0, p_end - seg_len)
    beat = win_norm[p_start:p_end].copy()
    if len(beat) >= input_size:
        beat = beat[:input_size]
    else:
        beat = np.pad(beat, (0, input_size - len(beat)))
    return beat.astype(np.float32)


def extract_ptb_beats(records, config):
    win_len = config.window_sec * config.target_fs
    X_all, y_all = [], []

    for rec_path, label in tqdm(records, desc="PTB records"):
        try:
            record = wfdb.rdrecord(rec_path)
        except Exception as e:
            print(f"  Skip {rec_path}: {e}")
            continue

        lead_names = [n.lower() for n in record.sig_name]
        ch         = lead_names.index("ii") if "ii" in lead_names else 0
        orig_fs    = int(record.fs)
        sig        = np.nan_to_num(record.p_signal[:, ch]).astype(np.float32)
        resampled  = _resample(sig, orig_fs, config.target_fs)
        target_len = len(resampled)

        for start in range(0, target_len - win_len + 1, win_len):
            win = resampled[start:start + win_len].copy()
            w_min, w_max = float(win.min()), float(win.max())
            if w_max == w_min:
                continue
            win_norm = (win - w_min) / (w_max - w_min)

            r_peaks = _find_r_peaks(win_norm, config.target_fs)
            if len(r_peaks) < 2:
                continue

            T = float(np.median(np.diff(r_peaks)))
            T = float(np.clip(T,
                              config.target_fs * 60 / 200,
                              config.target_fs * 60 / 30))

            for center in r_peaks:
                beat = _extract_beat(win_norm, int(center), T, config.input_size)
                X_all.append(beat)
                y_all.append(label)

    return (np.array(X_all, dtype=np.float32),
            np.array(y_all,  dtype=np.int64))


def _stratified_split(X, y, test_ratio, seed):
    """Beat-level stratified split."""
    rng = np.random.RandomState(seed)
    tr_idx, te_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = int(round(test_ratio * len(idx)))
        te_idx.extend(idx[:n_te].tolist())
        tr_idx.extend(idx[n_te:].tolist())
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)
    return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]


class PTBDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):         return len(self.X)
    def __getitem__(self, i):  return self.X[i], self.y[i]


def get_ptb_dataloaders(config):
    records = get_ptb_records(config.dataset_path)

    print("[PTB] Extracting beats...")
    X, y = extract_ptb_beats(records, config)
    print(f"[PTB] Total beats: {len(X)}  "
          f"(Normal={(y==0).sum()}, MI={(y==1).sum()})")

    X_tr, y_tr, X_te, y_te = _stratified_split(
        X, y, test_ratio=config.test_ratio, seed=config.seed
    )
    print(f"[PTB] Train: {len(X_tr)} | Test: {len(X_te)}")

    pin        = config.device == "cuda"
    persistent = config.num_workers > 0

    counts   = np.bincount(y_tr, minlength=2)
    class_w  = 1.0 / np.maximum(counts, 1)
    sample_w = class_w[y_tr]
    sampler  = WeightedRandomSampler(
        torch.DoubleTensor(sample_w), len(sample_w), replacement=True
    )

    train_loader = DataLoader(
        PTBDataset(X_tr, y_tr),
        batch_size=config.batch_size, sampler=sampler,
        num_workers=config.num_workers, pin_memory=pin,
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        PTBDataset(X_te, y_te),
        batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=pin,
        persistent_workers=persistent,
    )
    return train_loader, test_loader
