# ECG Arrhythmia Classification — Reproduction + Ablations

This project is a reproduction of a published deep learning approach for ECG heartbeat classification. We implement the proposed architecture from scratch, validate it against the reported benchmarks, and extend it with three ablation studies to analyse the contribution of key design choices.

---

## Overview

This project trains a 1-D ResNet on MIT-BIH to classify ECG beats into five AAMI arrhythmia categories, then transfers the learned backbone to PTB for binary myocardial-infarction (MI) detection.

**Reproduction targets**
| Task | Metric | Reported |
|---|---|---|
| MIT-BIH arrhythmia | Val accuracy | 93.4 % |
| PTB MI (transfer) | Test accuracy | 95.9 % |

---

## Repository Structure

```
ECG_Project/
├── config.py          # All hyper-parameters + ablation registry
├── model.py           # ECGResNet (configurable depth) + ECGResNetTransfer
├── data.py            # MIT-BIH beat extraction, splits, DataLoaders
├── data_ptb.py        # PTB record discovery & beat extraction
├── train.py           # Full training pipeline (MIT-BIH → PTB transfer)
├── train_transfer.py  # Stand-alone transfer training script
├── evaluate.py        # Reload checkpoints and run test-set evaluation
├── metrics.py         # Accuracy, classification report, confusion matrix
├── loss.py            # CrossEntropyLoss wrapper
├── utils.py           # set_seed, get_device, extract_representations
└── tsne.py            # t-SNE visualisation of 32-d GAP features
```

---

## Setup

```bash
pip install torch wfdb scipy scikit-learn tqdm wandb
```

Download datasets (auto-downloaded if missing):
- **MIT-BIH** Arrhythmia Database — `mitdb` via `wfdb`
- **PTB** Diagnostic ECG Database — `ptbdb` via `wfdb`

Update paths in `config.py`:
```python
MITBIH_PATH = "/path/to/mit-bih/"
PTB_PATH    = "/path/to/ptb/"
OUT_DIR     = "/path/to/output/"
```

---

## Running Experiments

All experiments use the same entry-point. Pass `--config` to select a variant:

```bash
# Baseline — full reproduction
python train.py --config baseline

# Ablation 1 — reduced batch size (32 instead of 128)
python train.py --config ablation1

# Ablation 2 — no class balancing
python train.py --config ablation2

# Ablation 3 — 3 residual blocks instead of 5
python train.py --config ablation3
```

Each run saves two checkpoints and two history arrays to `OUT_DIR`:
- `ecg_resnet_best_<config>.pt`
- `ecg_transfer_best_<config>.pt`
- `arrhy_history_<config>.npy`
- `transfer_history_<config>.npy`

---

## Ablation Studies

Each ablation isolates **one variable** against the baseline so the effect of each design choice can be measured independently.

### Ablation 1 — Reduced Batch Size (32 vs 128)

| Parameter | Baseline | Ablation 1 |
|---|---|---|
| `batch_size` | 128 | **32** |
| `use_balancing` | True | True |
| `n_res_blocks` | 5 | 5 |

**Motivation:** Smaller batches produce noisier gradient estimates, which can slow convergence but sometimes helps generalisation (known as the "batch-size effect"). This ablation tests whether the baseline batch size of 128 is important for reaching the reported accuracy, or whether the model is robust to this choice.

**Expected outcome:** Slower training (more iterations per epoch for the same data), potentially higher variance in validation accuracy curves.

---

### Ablation 2 — No Class Balancing

| Parameter | Baseline | Ablation 2 |
|---|---|---|
| `batch_size` | 128 | 128 |
| `use_balancing` | **True** | **False** |
| `n_res_blocks` | 5 | 5 |

**Motivation:** MIT-BIH is heavily imbalanced: the Normal (N) class makes up ~83 % of beats while S, F, and Q are rare. The baseline uses `WeightedRandomSampler` to equalise class frequency in each mini-batch. This ablation removes that sampler and lets the loader see the natural distribution, making it the single variable changed.

**Expected outcome:** Overall accuracy may remain high (dominated by N), but per-class recall for S, F, Q should degrade noticeably. The confusion matrix will highlight bias toward the majority class.

---

### Ablation 3 — 3 Residual Blocks Instead of 5

| Parameter | Baseline | Ablation 3 |
|---|---|---|
| `batch_size` | 128 | 128 |
| `use_balancing` | True | True |
| `n_res_blocks` | **5** | **3** |

**Motivation:** The baseline uses 5 residual blocks, each containing two Conv1d(k=5) layers and a MaxPool, giving the network significant depth to capture multi-scale ECG morphology. Reducing to 3 blocks decreases model capacity and receptive field. This tests whether the depth is necessary or whether a shallower model is sufficient.

**Expected outcome:** Slightly lower accuracy due to reduced representational capacity. The performance gap between baseline and ablation 3 quantifies how much of the paper's accuracy comes from the 5-block depth.

---

## Model Architecture

```
Input: (batch, 1, 300)
  └─ Conv1d(1→32, k=5)
  └─ N × ResidualBlock(32):
       conv1(k=5) → ReLU → conv2(k=5) → add skip → ReLU → MaxPool(k=5, s=2)
  └─ AdaptiveAvgPool1d(1)   →  32-d feature vector
  └─ FC(32→32) + ReLU
  └─ FC(32→32) + ReLU
  └─ FC(32→num_classes)
```

`N = 5` (baseline, ablations 1 & 2) or `N = 3` (ablation 3).

**Transfer learning:** The `first` conv, all residual blocks, GAP, and `fc1` are frozen. Only `fc2` and `out` are re-trained on PTB, matching the "last two weight layers" design used in the original approach.

---

## Signal Processing Pipeline

1. Load record with `wfdb`; prefer Lead MLII, fallback to II or channel 0
2. Resample to 125 Hz using polyphase resampling
3. Slide non-overlapping 10-second windows
4. Normalise each window to [0, 1]
5. Detect R-peaks: local maxima ≥ 0.9 with 250 ms minimum distance
6. Estimate T = median RR interval, clipped to physiological bounds
7. Segment 1.2T around each annotated beat
8. Zero-pad or truncate to 300 samples

---

## Evaluation

After training, run the evaluator to get per-class metrics:

```bash
python evaluate.py --config baseline
```

This reloads the saved test arrays and checkpoint, then prints accuracy, a full sklearn classification report (precision, recall, F1 per class), and the confusion matrix.

---

## Experiment Tracking

If `wandb` is installed, metrics are automatically logged per epoch under the project `ecg-arrhythmia`. Each config gets its own run name. To disable, simply uninstall `wandb` or set `WANDB_DISABLED=true`.

---


