"""
Probe: are the cached frozen-backbone features informative on CREMA-D?

Loads the pre-extracted feature caches used to train NB-B and answers:
  1. How much do clip-level features vary at all? (collapse check)
  2. Can a closed-form linear ridge regression on clip-mean features beat
     the constant mean-predictor baseline on the 5 behavioral labels?

If the linear probe cannot beat the mean predictor, the frozen backbone
features carry no usable emotion signal on CREMA-D and the NB-B collapse
is a feature problem, not an optimization problem.

Usage:
    python probe_features.py [trial_a|trial_b]
"""

import sys
from pathlib import Path

import numpy as np
import torch

trial = sys.argv[1] if len(sys.argv) > 1 else "trial_a"
cache = Path("outputs") / f"features_{trial}"

train_X = np.load(cache / "train_features.npy")   # (N, 8, 128)
train_y = np.load(cache / "train_labels.npy")     # (N, 5)
val_X   = np.load(cache / "val_features.npy")
val_y   = np.load(cache / "val_labels.npy")
train_t = np.load(cache / "train_trends.npy")
val_t   = np.load(cache / "val_trends.npy")

print(f"=== {trial} feature cache ===")
print(f"train: X{train_X.shape} y{train_y.shape}  val: X{val_X.shape} y{val_y.shape}")

# ---- 1. Feature variability -------------------------------------------------
Xm_train = train_X.mean(axis=1)   # clip-mean features (N, 128)
Xm_val   = val_X.mean(axis=1)

per_dim_std = Xm_train.std(axis=0)
print(f"\nClip-mean feature stats (train):")
print(f"  per-dim std : min={per_dim_std.min():.5f}  median={np.median(per_dim_std):.5f}  max={per_dim_std.max():.5f}")
print(f"  dims with std < 1e-4 : {(per_dim_std < 1e-4).sum()} / 128")
print(f"  overall mean abs value: {np.abs(Xm_train).mean():.5f}")

# Within-frame variation (does the backbone see different frames differently?)
frame_std = train_X.std(axis=1).mean()
print(f"  mean within-clip (across 8 frames) std: {frame_std:.5f}")

# ---- 2. Mean-predictor baseline ----------------------------------------------
traits = ["confidence", "anxiety", "engagement", "stability", "composed"]
mean_pred = train_y.mean(axis=0)
base_mae = np.abs(val_y - mean_pred[None, :]).mean(axis=0)
print(f"\nMean-predictor baseline val MAE:")
for t, m in zip(traits, base_mae):
    print(f"  {t:<12} {m:.4f}")
print(f"  {'MEAN':<12} {base_mae.mean():.4f}")

# ---- 3. Linear ridge probe (closed-form, torch only) -------------------------
def ridge_fit_predict(Xtr, ytr, Xte, lam=1.0):
    Xtr_t = torch.from_numpy(Xtr).double()
    ytr_t = torch.from_numpy(ytr).double()
    Xte_t = torch.from_numpy(Xte).double()
    # add bias column
    Xtr_t = torch.cat([Xtr_t, torch.ones(len(Xtr_t), 1, dtype=torch.float64)], dim=1)
    Xte_t = torch.cat([Xte_t, torch.ones(len(Xte_t), 1, dtype=torch.float64)], dim=1)
    d = Xtr_t.shape[1]
    A = Xtr_t.T @ Xtr_t + lam * torch.eye(d, dtype=torch.float64)
    W = torch.linalg.solve(A, Xtr_t.T @ ytr_t)
    return (Xte_t @ W).numpy()

probe_pred = ridge_fit_predict(Xm_train, train_y, Xm_val)
probe_mae = np.abs(val_y - probe_pred).mean(axis=0)
print(f"\nLinear ridge probe on clip-mean features — val MAE:")
for t, m in zip(traits, probe_mae):
    print(f"  {t:<12} {m:.4f}")
print(f"  {'MEAN':<12} {probe_mae.mean():.4f}")

improvement = (base_mae.mean() - probe_mae.mean()) / base_mae.mean() * 100
print(f"\nProbe improvement over mean predictor: {improvement:+.1f}%")

# ---- 4. Trend class distribution ---------------------------------------------
print(f"\nTrend label distribution:")
for name, arr in [("train", train_t), ("val", val_t)]:
    vals, counts = np.unique(arr, return_counts=True)
    dist = ", ".join(f"{v}={c} ({100*c/len(arr):.1f}%)" for v, c in zip(vals, counts))
    print(f"  {name}: {dist}")
