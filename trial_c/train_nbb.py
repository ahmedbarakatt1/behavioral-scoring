"""
Trial C NB-B3 training script.

Trains TrialCTemporalModel on CREMA-D with:
  1. Actor-aware split (80/10/10 by actor ID — no clip-level leakage).
  2. Pre-extraction of frozen ResNet-18 features (512-d) to .npy cache,
     with mtime-based invalidation against the NB-A3 checkpoint.
  3. Optuna HPO (15 trials) on the transformer lr and dropout
     (cheap — runs on cached features), or --skip-hpo to reuse stored params.
  4. 40-epoch final training with MSELoss + class-weighted CrossEntropyLoss
     (trend labels are ~94% "flat"; weighting prevents majority collapse).

Requires the NB-A3 best checkpoint (outputs/trial_c_nba_best.pth);
trial_c/train_nba.py must be run first.

Usage (from project root):
    python trial_c/train_nbb.py [--cremad PATH] [--backbone PATH] [--skip-hpo]
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.dataset_loader import CREMADDataset, actor_aware_split
from shared.metrics import mean_absolute_error_per_trait, trend_accuracy
from trial_c.model_nba import TrialCResNet
from trial_c.model_nbb import TrialCTemporalModel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRAITS_5: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed"
]
NUM_HPO_TRIALS:    int   = 15
HPO_EPOCHS:        int   = 5
FINAL_EPOCHS:      int   = 40
BATCH_SIZE:        int   = 32
TREND_LOSS_WEIGHT: float = 0.5
OUTPUTS_DIR:       Path  = Path("outputs")
FEAT_CACHE_DIR:    Path  = OUTPUTS_DIR / "features_trial_c"
CHECKPOINT_PATH:   Path  = OUTPUTS_DIR / "trial_c_nbb_best.pth"
RESULTS_PATH:      Path  = OUTPUTS_DIR / "trial_c_nbb_results.json"
BACKBONE_PATH:     Path  = OUTPUTS_DIR / "trial_c_nba_best.pth"

# CREMA-D mp4 conversions are cached by earlier trials in features_trial_a;
# reuse that cache_dir for the video files to avoid re-converting 7k clips.
_VIDEO_CACHE_DIR:  Path  = OUTPUTS_DIR / "features_trial_a"

_DEFAULT_CREMAD_ROOTS: List[Path] = [
    Path("data/crema-d"), Path("data/CREMA-D"), Path("data/crema_d"),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("trial_c.train_nbb")


# ---------------------------------------------------------------------------
# Pre-extracted feature Dataset
# ---------------------------------------------------------------------------

class PreExtractedDataset(Dataset):
    """
    Lightweight Dataset backed by pre-extracted frame features in memory.

    Args:
        features: Tensor (N, T, 512) — backbone features per clip.
        labels:   Tensor (N, 5)     — regression targets.
        trends:   Tensor (N,)       — trend class labels (0/1/2).
    """

    def __init__(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        trends: torch.Tensor,
    ) -> None:
        if not (len(features) == len(labels) == len(trends)):
            raise ValueError("Mismatched dataset lengths")
        self.features = features
        self.labels   = labels
        self.trends   = trends

    def __len__(self) -> int:
        """Return number of clips."""
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (features [T,512], label [5,], trend label scalar)."""
        return self.features[idx], self.labels[idx], self.trends[idx]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_path(candidates: List[Path], name: str) -> Path:
    """Return first existing candidate or raise FileNotFoundError."""
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"{name} not found. Tried: {[str(c) for c in candidates]}."
    )


def compute_trend_class_weights(trends: torch.Tensor) -> torch.Tensor:
    """
    Inverse-frequency class weights for the trend head.

    Args:
        trends: Tensor of integer trend labels (0/1/2).

    Returns:
        Float tensor of shape (3,) with weights total/(3*count_c).
    """
    counts = torch.bincount(trends.long(), minlength=3).float().clamp(min=1)
    return counts.sum() / (3.0 * counts)


def pre_extract_features(
    dataset: CREMADDataset,
    indices: List[int],
    backbone: TrialCResNet,
    device: torch.device,
    cache_dir: Path,
    split_name: str,
    backbone_path: Optional[Path] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the frozen backbone over every clip in ``indices`` and cache results.

    If ``backbone_path`` mtime is newer than the cache, the cache is
    invalidated so a retrained NB-A3 is not silently ignored.

    Args:
        dataset:       CREMADDataset instance.
        indices:       Clip indices to process.
        backbone:      Frozen TrialCResNet.
        device:        Compute device.
        cache_dir:     Directory for .npy cache files.
        split_name:    "train", "val", or "test".
        backbone_path: Optional path to the NB-A3 checkpoint for staleness check.

    Returns:
        Tuple (features [N, T, 512], labels [N, 5], trends [N,]).
    """
    feat_file  = cache_dir / f"{split_name}_features.npy"
    label_file = cache_dir / f"{split_name}_labels.npy"
    trend_file = cache_dir / f"{split_name}_trends.npy"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_valid = feat_file.exists() and label_file.exists() and trend_file.exists()
    if cache_valid and backbone_path is not None and backbone_path.exists():
        if backbone_path.stat().st_mtime > feat_file.stat().st_mtime:
            logger.info(
                "NB-A3 checkpoint is newer than cached %s features — regenerating.",
                split_name,
            )
            cache_valid = False

    if cache_valid:
        logger.info("Loading cached features for %s split", split_name)
        return (
            torch.from_numpy(np.load(feat_file)),
            torch.from_numpy(np.load(label_file)),
            torch.from_numpy(np.load(trend_file)),
        )

    logger.info(
        "Pre-extracting backbone features for %s split (%d clips) …",
        split_name, len(indices),
    )
    backbone.eval()
    all_feats:  List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_trends: List[int]        = []

    with torch.no_grad():
        for i, idx in enumerate(indices):
            frames, label, trend = dataset[idx]            # (8,3,224,224), (5,), int
            frames = frames.to(device)
            feat = backbone.extract_features(frames)       # (8, 512)
            all_feats.append(feat.cpu().numpy())
            all_labels.append(label.numpy())
            all_trends.append(trend)
            if (i + 1) % 200 == 0:
                logger.info("  … %d / %d clips processed", i + 1, len(indices))

    feats_arr  = np.stack(all_feats).astype(np.float32)
    labels_arr = np.stack(all_labels).astype(np.float32)
    trends_arr = np.array(all_trends, dtype=np.int64)

    np.save(feat_file,  feats_arr)
    np.save(label_file, labels_arr)
    np.save(trend_file, trends_arr)
    logger.info("Cached %s features → %s", split_name, cache_dir)

    return (
        torch.from_numpy(feats_arr),
        torch.from_numpy(labels_arr),
        torch.from_numpy(trends_arr),
    )


def train_epoch(
    model: TrialCTemporalModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    reg_criterion: nn.Module,
    cls_criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch on pre-extracted features; return mean loss."""
    model.train()
    total_loss = 0.0
    n_samples  = 0
    for feats, labels, trends in loader:
        feats, labels = feats.to(device), labels.to(device)
        trends = trends.to(device)
        optimizer.zero_grad()
        reg_out, trend_logits = model.forward_from_features(feats)
        loss = reg_criterion(reg_out, labels) \
            + TREND_LOSS_WEIGHT * cls_criterion(trend_logits, trends)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * feats.size(0)
        n_samples  += feats.size(0)
    return total_loss / n_samples


def evaluate(
    model: TrialCTemporalModel,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], float, float]:
    """Validation pass; return (per_trait_mae, mean_mae, trend_accuracy)."""
    model.eval()
    all_reg_preds:   List[torch.Tensor] = []
    all_reg_targets: List[torch.Tensor] = []
    all_trend_preds: List[torch.Tensor] = []
    all_trend_true:  List[torch.Tensor] = []
    with torch.no_grad():
        for feats, labels, trends in loader:
            feats = feats.to(device)
            reg_out, trend_logits = model.forward_from_features(feats)
            all_reg_preds.append(reg_out.cpu())
            all_reg_targets.append(labels)
            all_trend_preds.append(trend_logits.argmax(dim=1).cpu())
            all_trend_true.append(trends)
    reg_preds   = torch.cat(all_reg_preds)
    reg_targets = torch.cat(all_reg_targets)
    per_trait = mean_absolute_error_per_trait(reg_preds, reg_targets, trait_names=TRAITS_5)
    mean_mae  = float(sum(per_trait.values()) / len(per_trait))
    t_acc     = trend_accuracy(torch.cat(all_trend_preds), torch.cat(all_trend_true))
    return per_trait, mean_mae, t_acc


# ---------------------------------------------------------------------------
# Optuna objective and final training
# ---------------------------------------------------------------------------

def optuna_objective(
    trial: optuna.Trial,
    train_loader: DataLoader,
    val_loader: DataLoader,
    backbone_path: Optional[Path],
    device: torch.device,
    trend_weights: torch.Tensor,
) -> float:
    """HPO objective for NB-B3 (transformer lr and dropout)."""
    lr      = trial.suggest_float("lr",      1e-4, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.1,  0.5)

    model     = TrialCTemporalModel(backbone_path=backbone_path, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    reg_crit = nn.MSELoss()
    cls_crit = nn.CrossEntropyLoss(weight=trend_weights.to(device))

    best_mae = float("inf")
    for epoch in range(HPO_EPOCHS):
        train_epoch(model, train_loader, optimizer, reg_crit, cls_crit, device)
        _, mean_mae, _ = evaluate(model, val_loader, device)
        best_mae = min(best_mae, mean_mae)
        trial.report(mean_mae, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
    return best_mae


def final_train(
    best_params: Dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    backbone_path: Optional[Path],
    device: torch.device,
    trend_weights: torch.Tensor,
) -> Tuple[TrialCTemporalModel, float, int, float]:
    """Full 40-epoch training; returns (model, best_mae, best_epoch, best_t_acc)."""
    model     = TrialCTemporalModel(
        backbone_path=backbone_path, dropout=best_params["dropout"]
    ).to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=best_params["lr"]
    )
    reg_crit = nn.MSELoss()
    cls_crit = nn.CrossEntropyLoss(weight=trend_weights.to(device))

    best_mae   = float("inf")
    best_epoch = 0
    best_t_acc = 0.0
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, FINAL_EPOCHS + 1):
        t_loss = train_epoch(model, train_loader, optimizer, reg_crit, cls_crit, device)
        per_trait, mean_mae, t_acc = evaluate(model, val_loader, device)

        if mean_mae < best_mae:
            best_mae   = mean_mae
            best_epoch = epoch
            best_t_acc = t_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)

        logger.info(
            "Epoch %02d/%02d | train_loss=%.5f | val_MAE_mean=%.5f | "
            "trend_acc=%.4f | "
            "confidence=%.4f anxiety=%.4f engagement=%.4f "
            "stability=%.4f composed=%.4f",
            epoch, FINAL_EPOCHS, t_loss, mean_mae, t_acc,
            per_trait["confidence"], per_trait["anxiety"],
            per_trait["engagement"], per_trait["stability"],
            per_trait["composed"],
        )

    logger.info(
        "Final training done. Best val MAE=%.5f (trend_acc=%.4f) at epoch %d.",
        best_mae, best_t_acc, best_epoch,
    )
    return model, best_mae, best_epoch, best_t_acc


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Actor-split → pre-extract → HPO → final training → save results JSON."""
    parser = argparse.ArgumentParser(description="Train Trial C NB-B3 (TrialCTemporalModel)")
    parser.add_argument("--cremad",   type=Path, default=None)
    parser.add_argument("--backbone", type=Path, default=BACKBONE_PATH)
    parser.add_argument("--skip-hpo", action="store_true",
                        help="Skip Optuna HPO and reuse best params from the "
                             "existing results JSON (falls back to defaults)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    cremad_root   = args.cremad or find_path(_DEFAULT_CREMAD_ROOTS, "CREMA-D")
    backbone_path: Optional[Path] = args.backbone if args.backbone.exists() else None
    if backbone_path is None:
        logger.warning("NB-A3 checkpoint not found — run trial_c/train_nba.py first.")

    dataset = CREMADDataset(cremad_root, cache_dir=_VIDEO_CACHE_DIR)
    pairs   = dataset.get_actor_sample_pairs()
    index_pairs = [(a, i) for i, (a, _) in enumerate(pairs)]
    train_pairs, val_pairs, test_pairs = actor_aware_split(index_pairs)

    train_idx = [i for _, i in train_pairs]
    val_idx   = [i for _, i in val_pairs]

    train_actors = {a for a, _ in train_pairs}
    test_actors  = {a for a, _ in test_pairs}
    assert len(train_actors & test_actors) == 0, "Actor leakage detected!"

    # ── Pre-extract backbone features ─────────────────────────────────────
    backbone = TrialCResNet(pretrained=False).to(device)
    if backbone_path is not None:
        backbone.load_state_dict(torch.load(backbone_path, map_location=device))
    for p in backbone.parameters():
        p.requires_grad = False

    train_feats, train_labels, train_trends = pre_extract_features(
        dataset, train_idx, backbone, device, FEAT_CACHE_DIR, "train", backbone_path
    )
    val_feats, val_labels, val_trends = pre_extract_features(
        dataset, val_idx, backbone, device, FEAT_CACHE_DIR, "val", backbone_path
    )

    train_loader = DataLoader(
        PreExtractedDataset(train_feats, train_labels, train_trends),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        PreExtractedDataset(val_feats, val_labels, val_trends),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    )

    trend_weights = compute_trend_class_weights(train_trends)
    logger.info("Trend class weights: %s", [round(w, 3) for w in trend_weights.tolist()])

    # ── Optuna HPO (or reuse stored params) ────────────────────────────────
    if args.skip_hpo:
        best_params = {"lr": 1e-3, "dropout": 0.2}
        if RESULTS_PATH.exists():
            stored = json.loads(RESULTS_PATH.read_text()).get("best_hpo_params", {})
            best_params.update(stored)
        logger.info("Skipping HPO — using params: %s", best_params)
    else:
        logger.info("Optuna HPO — %d trials × %d epochs", NUM_HPO_TRIALS, HPO_EPOCHS)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="minimize",
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2),
        )
        study.optimize(
            lambda t: optuna_objective(
                t, train_loader, val_loader, backbone_path, device, trend_weights
            ),
            n_trials=NUM_HPO_TRIALS,
        )
        best_params = study.best_params
        logger.info("HPO complete. Best params: %s (val_MAE=%.5f)",
                    best_params, study.best_value)

    # ── Final training ─────────────────────────────────────────────────────
    _, best_mae, best_epoch, best_t_acc = final_train(
        best_params, train_loader, val_loader, backbone_path, device, trend_weights
    )

    best_model = TrialCTemporalModel(
        backbone_path=backbone_path, dropout=best_params["dropout"]
    ).to(device)
    best_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    per_trait_final, _, trend_acc_final = evaluate(best_model, val_loader, device)

    results = {
        "trial":           "trial_c_nbb",
        "best_epoch":      best_epoch,
        "best_val_mae":    best_mae,
        "trend_accuracy":  trend_acc_final,
        "per_trait_mae":   per_trait_final,
        "best_hpo_params": best_params,
        "final_epochs":    FINAL_EPOCHS,
        "hpo_trials":      0 if args.skip_hpo else NUM_HPO_TRIALS,
        "pretrained":      "backbone: ResNet18 ImageNet (user-authorized exemption)",
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    logger.info("Results saved → %s", RESULTS_PATH)


if __name__ == "__main__":
    main()
