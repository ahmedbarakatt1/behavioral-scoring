"""
Trial A NB-B1 training script.

Trains TrialATemporalModel on CREMA-D with:
  1. Actor-aware split (80/10/10 by actor ID — no clip-level leakage).
  2. Pre-extraction of backbone features to .npy to avoid re-running frozen CNN.
  3. Optuna HPO (15 trials) on the transformer lr and dropout.
  4. 40-epoch final training with combined MSELoss + CrossEntropyLoss.

Requires the NB-A1 best checkpoint (outputs/trial_a_nba_best.pth) as the
frozen backbone; train_nba.py must be run first.

Usage (from project root):
    python trial_a/train_nbb.py [--cremad PATH] [--backbone PATH]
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
from trial_a.model_nba import TrialACNN
from trial_a.model_nbb import TrialATemporalModel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRAITS_5: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed"
]
NUM_HPO_TRIALS:  int   = 15
HPO_EPOCHS:      int   = 5
FINAL_EPOCHS:    int   = 40
BATCH_SIZE:      int   = 32
TREND_LOSS_WEIGHT: float = 0.5    # weight for CrossEntropyLoss in combined loss
OUTPUTS_DIR:     Path  = Path("outputs")
FEAT_CACHE_DIR:  Path  = OUTPUTS_DIR / "features_trial_a"
CHECKPOINT_PATH: Path  = OUTPUTS_DIR / "trial_a_nbb_best.pth"
RESULTS_PATH:    Path  = OUTPUTS_DIR / "trial_a_nbb_results.json"
BACKBONE_PATH:   Path  = OUTPUTS_DIR / "trial_a_nba_best.pth"

_DEFAULT_CREMAD_ROOTS: List[Path] = [
    Path("data/crema-d"), Path("data/CREMA-D"), Path("data/crema_d"),
    Path("datasets/crema-d"),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("trial_a.train_nbb")


# ---------------------------------------------------------------------------
# Pre-extracted feature Dataset
# ---------------------------------------------------------------------------

class PreExtractedDataset(Dataset):
    """
    Lightweight Dataset that loads pre-extracted frame features from memory.

    Args:
        features: Tensor of shape (N, T, 128) — one row per clip.
        labels:   Tensor of shape (N, 5) — regression targets.
        trends:   Tensor of shape (N,)   — trend class labels (0/1/2).
    """

    def __init__(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        trends: torch.Tensor,
    ) -> None:
        if len(features) != len(labels) or len(features) != len(trends):
            raise ValueError(
                f"Length mismatch: features={len(features)}, "
                f"labels={len(labels)}, trends={len(trends)}"
            )
        self.features = features
        self.labels   = labels
        self.trends   = trends

    def __len__(self) -> int:
        """Return number of clips."""
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (features [T,128], label [5,], trend label scalar)."""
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
        f"{name} not found. Tried: {[str(c) for c in candidates]}. "
        "Download from Kaggle and place at one of these paths."
    )


def pre_extract_features(
    dataset: CREMADDataset,
    indices: List[int],
    backbone: TrialACNN,
    device: torch.device,
    cache_dir: Path,
    split_name: str,
    backbone_path: Optional[Path] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the frozen backbone over every clip in ``indices`` and cache results.

    Features are saved to ``{cache_dir}/{split_name}.npy`` so subsequent runs
    skip re-extraction (reduces training time by ~80%).  If ``backbone_path``
    is provided and its mtime is newer than the cached files, the cache is
    automatically invalidated so a retrained NB-A1 is not silently ignored.

    Args:
        dataset:       CREMADDataset instance.
        indices:       List of sample indices to process.
        backbone:      Frozen TrialACNN (requires_grad=False on all params).
        device:        Compute device.
        cache_dir:     Directory for .npy cache files.
        split_name:    One of "train" / "val" / "test" — used for filename.
        backbone_path: Optional path to the NB-A1 checkpoint; used to detect
                       stale cache when the backbone has been retrained.

    Returns:
        Tuple (features [N, T, 128], labels [N, 5], trends [N,]).
    """
    feat_file   = cache_dir / f"{split_name}_features.npy"
    label_file  = cache_dir / f"{split_name}_labels.npy"
    trend_file  = cache_dir / f"{split_name}_trends.npy"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_valid = feat_file.exists() and label_file.exists() and trend_file.exists()
    if cache_valid and backbone_path is not None and backbone_path.exists():
        backbone_mtime = backbone_path.stat().st_mtime
        cache_mtime    = feat_file.stat().st_mtime
        if backbone_mtime > cache_mtime:
            logger.info(
                "NB-A1 checkpoint is newer than cached %s features — regenerating.",
                split_name,
            )
            cache_valid = False

    if cache_valid:
        logger.info("Loading cached features for %s split from %s", split_name, cache_dir)
        feats  = torch.from_numpy(np.load(feat_file))
        labels = torch.from_numpy(np.load(label_file))
        trends = torch.from_numpy(np.load(trend_file))
        return feats, labels, trends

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
            frames = frames.unsqueeze(0).to(device)        # (1, 8, 3, 224, 224)
            B, T, C, H, W = frames.shape
            flat   = frames.view(B * T, C, H, W)
            feat   = backbone.extract_features(flat)       # (8, 128)
            all_feats.append(feat.cpu().numpy())
            all_labels.append(label.numpy())
            all_trends.append(trend)
            if (i + 1) % 200 == 0:
                logger.info("  … %d / %d clips processed", i + 1, len(indices))

    feats_arr  = np.stack(all_feats)                       # (N, 8, 128)
    labels_arr = np.stack(all_labels)                      # (N, 5)
    trends_arr = np.array(all_trends, dtype=np.int64)      # (N,)

    np.save(feat_file,  feats_arr)
    np.save(label_file, labels_arr)
    np.save(trend_file, trends_arr)
    logger.info("Cached %s features → %s", split_name, cache_dir)

    feats  = torch.from_numpy(feats_arr)
    labels = torch.from_numpy(labels_arr)
    trends = torch.from_numpy(trends_arr)
    return feats, labels, trends


def train_epoch(
    model: TrialATemporalModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    reg_criterion: nn.Module,
    cls_criterion: nn.Module,
    device: torch.device,
    trend_weight: float = TREND_LOSS_WEIGHT,
) -> float:
    """
    Run one training epoch on pre-extracted features.

    Loss = MSELoss(reg_preds, reg_targets) + trend_weight × CrossEntropyLoss(trend_logits, trend_labels).

    Args:
        model:        TrialATemporalModel in training mode.
        loader:       DataLoader yielding (features, labels, trends).
        optimizer:    Adam optimiser.
        reg_criterion: MSELoss.
        cls_criterion: CrossEntropyLoss (operates on raw logits — no Sigmoid/Softmax).
        device:       Compute device.
        trend_weight: Weight for the trend classification loss.

    Returns:
        Mean combined loss for the epoch.
    """
    model.train()
    total_loss = 0.0
    n_samples  = 0

    for feats, labels, trends in loader:
        feats   = feats.to(device)          # (B, 8, 128)
        labels  = labels.to(device)
        trends  = trends.to(device)

        optimizer.zero_grad()
        reg_out, trend_logits = model.forward_from_features(feats)

        reg_loss   = reg_criterion(reg_out, labels)
        trend_loss = cls_criterion(trend_logits, trends)
        loss       = reg_loss + trend_weight * trend_loss

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * feats.size(0)
        n_samples  += feats.size(0)

    return total_loss / n_samples


def evaluate(
    model: TrialATemporalModel,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], float, float]:
    """
    Run validation pass on pre-extracted features.

    Args:
        model:  TrialATemporalModel.
        loader: Validation DataLoader.
        device: Compute device.

    Returns:
        Tuple (per_trait_mae, mean_mae, trend_acc).
    """
    model.eval()
    all_reg_preds:   List[torch.Tensor] = []
    all_reg_targets: List[torch.Tensor] = []
    all_trend_preds: List[torch.Tensor] = []
    all_trend_true:  List[torch.Tensor] = []

    with torch.no_grad():
        for feats, labels, trends in loader:
            feats  = feats.to(device)
            reg_out, trend_logits = model.forward_from_features(feats)
            all_reg_preds.append(reg_out.cpu())
            all_reg_targets.append(labels)
            all_trend_preds.append(trend_logits.argmax(dim=1).cpu())
            all_trend_true.append(trends)

    reg_preds   = torch.cat(all_reg_preds)
    reg_targets = torch.cat(all_reg_targets)
    trend_preds = torch.cat(all_trend_preds)
    trend_true  = torch.cat(all_trend_true)

    per_trait = mean_absolute_error_per_trait(reg_preds, reg_targets, trait_names=TRAITS_5)
    mean_mae  = float(sum(per_trait.values()) / len(per_trait))
    t_acc     = trend_accuracy(trend_preds, trend_true)
    return per_trait, mean_mae, t_acc


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def compute_trend_class_weights(trends: torch.Tensor) -> torch.Tensor:
    """
    Inverse-frequency class weights for the trend head.

    CREMA-D trend labels are ~94% "flat"; an unweighted CrossEntropyLoss lets
    the head collapse to always predicting the majority class.

    Args:
        trends: Tensor of integer trend labels (0/1/2).

    Returns:
        Float tensor of shape (3,) with weights total/(3*count_c).
    """
    counts = torch.bincount(trends.long(), minlength=3).float().clamp(min=1)
    return counts.sum() / (3.0 * counts)


def optuna_objective(
    trial: optuna.Trial,
    train_loader: DataLoader,
    val_loader: DataLoader,
    backbone_path: Optional[Path],
    device: torch.device,
    trend_weights: Optional[torch.Tensor] = None,
) -> float:
    """
    Optuna objective for NB-B1 HPO (transformer lr and dropout).

    Args:
        trial:         Optuna trial object.
        train_loader:  Training DataLoader (pre-extracted features).
        val_loader:    Validation DataLoader.
        backbone_path: Path to NB-A1 checkpoint (may be None for random backbone).
        device:        Compute device.
        trend_weights: Class weights for the trend CrossEntropyLoss.

    Returns:
        Best validation MAE across HPO_EPOCHS epochs.
    """
    lr      = trial.suggest_float("lr",      1e-4, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.1,  0.5)

    model        = TrialATemporalModel(backbone_path=backbone_path, dropout=dropout).to(device)
    optimizer    = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    reg_crit = nn.MSELoss()
    cls_crit = nn.CrossEntropyLoss(
        weight=trend_weights.to(device) if trend_weights is not None else None
    )

    best_mae = float("inf")
    for epoch in range(HPO_EPOCHS):
        train_epoch(model, train_loader, optimizer, reg_crit, cls_crit, device)
        _, mean_mae, _ = evaluate(model, val_loader, device)
        best_mae = min(best_mae, mean_mae)
        trial.report(mean_mae, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_mae


# ---------------------------------------------------------------------------
# Final training
# ---------------------------------------------------------------------------

def final_train(
    best_params: Dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    backbone_path: Optional[Path],
    device: torch.device,
    trend_weights: Optional[torch.Tensor] = None,
) -> Tuple[TrialATemporalModel, float, int, float]:
    """
    Full 40-epoch training with HPO-optimised hyperparameters.

    Args:
        best_params:   Dict with 'lr' and 'dropout' from Optuna.
        train_loader:  Training DataLoader (pre-extracted features).
        val_loader:    Validation DataLoader.
        backbone_path: Path to NB-A1 checkpoint.
        device:        Compute device.
        trend_weights: Class weights for the trend CrossEntropyLoss.

    Returns:
        Tuple (model, best_val_mae, best_epoch, best_trend_acc).
    """
    lr      = best_params["lr"]
    dropout = best_params["dropout"]

    model     = TrialATemporalModel(backbone_path=backbone_path, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    reg_crit = nn.MSELoss()
    cls_crit = nn.CrossEntropyLoss(
        weight=trend_weights.to(device) if trend_weights is not None else None
    )

    best_mae   = float("inf")
    best_epoch = 0
    best_t_acc = 0.0
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, FINAL_EPOCHS + 1):
        t_loss                      = train_epoch(
            model, train_loader, optimizer, reg_crit, cls_crit, device
        )
        per_trait, mean_mae, t_acc  = evaluate(model, val_loader, device)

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
    parser = argparse.ArgumentParser(description="Train Trial A NB-B1 (TrialATemporalModel)")
    parser.add_argument("--cremad",   type=Path, default=None,
                        help="Path to CREMA-D root directory")
    parser.add_argument("--backbone", type=Path, default=BACKBONE_PATH,
                        help="Path to NB-A1 checkpoint (default: outputs/trial_a_nba_best.pth)")
    parser.add_argument("--skip-hpo", action="store_true",
                        help="Skip Optuna HPO and reuse best params from the "
                             "existing results JSON (falls back to defaults)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    cremad_root = args.cremad or find_path(_DEFAULT_CREMAD_ROOTS, "CREMA-D")
    logger.info("CREMA-D root: %s", cremad_root)

    backbone_path: Optional[Path] = args.backbone if args.backbone.exists() else None
    if backbone_path is None:
        logger.warning(
            "NB-A1 checkpoint not found at %s — backbone uses random weights. "
            "Run train_nba.py first for best results.", args.backbone,
        )

    # ── Load dataset and actor-aware split ────────────────────────────────
    dataset = CREMADDataset(cremad_root, cache_dir=FEAT_CACHE_DIR)
    pairs   = dataset.get_actor_sample_pairs()   # [(actor_id, metadata), …]

    # Convert pairs to index-keyed lists for pre-extraction
    index_pairs = [(actor_id, i) for i, (actor_id, _) in enumerate(pairs)]
    train_pairs, val_pairs, test_pairs = actor_aware_split(index_pairs)

    train_idx = [idx for _, idx in train_pairs]
    val_idx   = [idx for _, idx in val_pairs]
    test_idx  = [idx for _, idx in test_pairs]

    # Verify no actor leakage between train and test
    train_actors = {a for a, _ in train_pairs}
    test_actors  = {a for a, _ in test_pairs}
    assert len(train_actors & test_actors) == 0, "Actor leakage between train and test!"

    logger.info(
        "Actor-aware split: %d train / %d val / %d test clips",
        len(train_idx), len(val_idx), len(test_idx),
    )

    # ── Pre-extract backbone features ────────────────────────────────────
    backbone = TrialACNN().to(device)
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

    train_ds     = PreExtractedDataset(train_feats, train_labels, train_trends)
    val_ds       = PreExtractedDataset(val_feats,   val_labels,   val_trends)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0)

    # Trend labels are ~94% "flat" — weight the CE loss so the trend head
    # cannot trivially collapse to the majority class.
    trend_weights = compute_trend_class_weights(train_trends)
    logger.info("Trend class weights: %s", [round(w, 3) for w in trend_weights.tolist()])

    # ── Optuna HPO (or reuse stored params) ───────────────────────────────
    if args.skip_hpo:
        best_params = {"lr": 1e-3, "dropout": 0.2}
        if RESULTS_PATH.exists():
            stored = json.loads(RESULTS_PATH.read_text()).get("best_hpo_params", {})
            best_params.update(stored)
        logger.info("Skipping HPO — using params: %s", best_params)
    else:
        logger.info(
            "Optuna HPO — %d trials × %d epochs", NUM_HPO_TRIALS, HPO_EPOCHS
        )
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
        logger.info(
            "HPO complete. Best params: %s  (val_MAE=%.5f)", best_params, study.best_value
        )

    # ── Final 40-epoch training ───────────────────────────────────────────
    logger.info("Final training — %d epochs with %s", FINAL_EPOCHS, best_params)
    _, best_mae, best_epoch, best_t_acc = final_train(
        best_params, train_loader, val_loader, backbone_path, device, trend_weights
    )

    # Reload best checkpoint for per-trait breakdown
    best_model = TrialATemporalModel(
        backbone_path=backbone_path, dropout=best_params["dropout"]
    ).to(device)
    best_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    per_trait_final, _, trend_acc_final = evaluate(best_model, val_loader, device)

    # ── Save results JSON ─────────────────────────────────────────────────
    results = {
        "trial":           "trial_a_nbb",
        "best_epoch":      best_epoch,
        "best_val_mae":    best_mae,
        "trend_accuracy":  trend_acc_final,
        "per_trait_mae":   per_trait_final,
        "best_hpo_params": best_params,
        "final_epochs":    FINAL_EPOCHS,
        "hpo_trials":      NUM_HPO_TRIALS,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    logger.info("Results saved → %s", RESULTS_PATH)


if __name__ == "__main__":
    main()
