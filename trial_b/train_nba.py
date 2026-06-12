"""
Trial B NB-A2 training script.

Trains TrialBViT on RAF-DB with Optuna hyperparameter search (15 trials) followed
by a 40-epoch final training run with the best lr and dropout.
Evaluates on FER2013 for cross-dataset generalisation (never trains on FER2013).
Saves best checkpoint and results JSON.

Usage (from project root):
    python trial_b/train_nba.py [--rafdb PATH] [--fer2013 PATH]
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.dataset_loader import (
    EMOTION_CLASSES,
    FER2013Dataset,
    RAFDBDataset,
    _TRAIN_IMAGE_TRANSFORM,
)
from shared.metrics import cross_dataset_eval, mean_absolute_error_per_trait
from trial_b.model_nba import TrialBViT

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRAITS_6: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed", "interview"
]
NUM_HPO_TRIALS: int   = 15
HPO_EPOCHS:     int   = 5
FINAL_EPOCHS:   int   = 40
BATCH_SIZE:     int   = 32     # ViT uses more memory than CNN per sample
VAL_FRACTION:   float = 0.15
EMOTION_LOSS_WEIGHT: float = 1.0   # weight of auxiliary emotion CE loss
OUTPUTS_DIR:    Path  = Path("outputs")
CHECKPOINT_PATH: Path = OUTPUTS_DIR / "trial_b_nba_best.pth"
RESULTS_PATH:    Path = OUTPUTS_DIR / "trial_b_nba_results.json"

_DEFAULT_RAFDB_ROOTS: List[Path] = [
    Path("data/raf-db/DATASET/train"), Path("data/RAF-DB/DATASET/train"),
    Path("data/raf-db"), Path("data/RAF-DB"), Path("data/raf_db"),
    Path("datasets/raf-db"), Path("datasets/RAF-DB"),
]
_DEFAULT_FER2013_CSV: List[Path] = [
    Path("data/fer2013/fer2013.csv"), Path("data/FER2013/fer2013.csv"),
    Path("datasets/fer2013/fer2013.csv"),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("trial_b.train_nba")


# ---------------------------------------------------------------------------
# Helpers — identical structure to trial_a/train_nba.py
# ---------------------------------------------------------------------------

def find_path(candidates: List[Path], name: str) -> Path:
    """Return first existing candidate or raise FileNotFoundError."""
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"{name} not found. Tried: {[str(c) for c in candidates]}."
    )


def make_loaders(
    rafdb_root: Path,
    batch_size: int,
    val_fraction: float = VAL_FRACTION,
) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
    """
    Build train and validation DataLoaders from a RAF-DB root directory.

    Training split uses strong augmentation (_TRAIN_IMAGE_TRANSFORM); validation
    split uses the plain resize-only transform.  The index split matches a
    ``random_split(..., seed=42)`` call.  Both loaders yield
    (image, label_6, emotion_idx) triples.

    Returns:
        Tuple (train_loader, val_loader, emotion_class_weights) where the
        weights are inverse-frequency weights over the training split for
        the auxiliary CrossEntropyLoss.
    """
    tmp_ds = RAFDBDataset(rafdb_root)
    n = len(tmp_ds)
    n_val   = max(1, int(n * val_fraction))
    n_train = n - n_val
    all_indices = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()
    train_indices = all_indices[:n_train]
    val_indices   = all_indices[n_train:]

    train_full = RAFDBDataset(rafdb_root, transform=_TRAIN_IMAGE_TRANSFORM,
                              return_emotion=True)
    val_full   = RAFDBDataset(rafdb_root, return_emotion=True)

    train_ds = Subset(train_full, train_indices)
    val_ds   = Subset(val_full,   val_indices)

    counts = torch.zeros(len(EMOTION_CLASSES), dtype=torch.float32)
    for idx in train_indices:
        _, emotion = train_full.samples[idx]
        counts[EMOTION_CLASSES.index(emotion)] += 1
    class_weights = counts.sum() / (len(EMOTION_CLASSES) * counts.clamp(min=1))

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
    )
    logger.info(
        "RAF-DB split: %d train / %d val samples | class counts: %s",
        n_train, n_val, counts.tolist(),
    )
    return train_loader, val_loader, class_weights


def train_epoch(
    model: TrialBViT,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    emotion_criterion: Optional[nn.Module] = None,
) -> float:
    """
    Run one training epoch; return mean combined loss.

    Loss = L1(scores, labels) + EMOTION_LOSS_WEIGHT × CE(emotion_logits, emotion_idx).
    """
    model.train()
    total_loss = 0.0
    n_samples  = 0
    for images, labels, emotions in loader:
        images, labels = images.to(device), labels.to(device)
        emotions = emotions.to(device)
        optimizer.zero_grad()
        preds, emotion_logits = model.forward_with_emotion(images)
        loss = criterion(preds, labels)
        if emotion_criterion is not None:
            loss = loss + EMOTION_LOSS_WEIGHT * emotion_criterion(emotion_logits, emotions)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        n_samples  += images.size(0)
    return total_loss / n_samples


def evaluate(
    model: TrialBViT,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], float, float]:
    """Run validation; return per-trait MAE dict, mean MAE, and emotion accuracy."""
    model.eval()
    all_preds:   List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    n_correct = 0
    n_total   = 0
    with torch.no_grad():
        for images, labels, emotions in loader:
            images = images.to(device)
            preds, emotion_logits = model.forward_with_emotion(images)
            all_preds.append(preds.cpu())
            all_targets.append(labels)
            n_correct += int((emotion_logits.argmax(dim=1).cpu() == emotions).sum())
            n_total   += len(emotions)
    preds_t   = torch.cat(all_preds)
    targets_t = torch.cat(all_targets)
    per_trait = mean_absolute_error_per_trait(preds_t, targets_t, trait_names=TRAITS_6)
    mean_mae  = float(sum(per_trait.values()) / len(per_trait))
    return per_trait, mean_mae, n_correct / max(n_total, 1)


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def optuna_objective(
    trial: optuna.Trial,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
) -> float:
    """HPO objective: short training run returning best val MAE."""
    lr      = trial.suggest_float("lr",      1e-4, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.1,  0.5)

    model     = TrialBViT(dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()
    emotion_criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    best_mae = float("inf")
    for epoch in range(HPO_EPOCHS):
        train_epoch(model, train_loader, optimizer, criterion, device,
                    emotion_criterion=emotion_criterion)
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
    device: torch.device,
    class_weights: torch.Tensor,
) -> Tuple[TrialBViT, float, int, float]:
    """Full 40-epoch training with HPO-optimised hyperparameters."""
    lr      = best_params["lr"]
    dropout = best_params["dropout"]

    model     = TrialBViT(dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()
    emotion_criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINAL_EPOCHS)

    best_mae   = float("inf")
    best_epoch = 0
    best_emo_acc = 0.0
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, FINAL_EPOCHS + 1):
        t_loss = train_epoch(model, train_loader, optimizer, criterion, device,
                             emotion_criterion=emotion_criterion)
        per_trait, mean_mae, emo_acc = evaluate(model, val_loader, device)
        scheduler.step()

        if mean_mae < best_mae:
            best_mae   = mean_mae
            best_epoch = epoch
            best_emo_acc = emo_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)

        logger.info(
            "Epoch %02d/%02d | train_loss=%.5f | val_MAE_mean=%.5f | "
            "emotion_acc=%.4f | "
            "confidence=%.4f anxiety=%.4f engagement=%.4f "
            "stability=%.4f composed=%.4f interview=%.4f",
            epoch, FINAL_EPOCHS, t_loss, mean_mae, emo_acc,
            per_trait["confidence"], per_trait["anxiety"],
            per_trait["engagement"], per_trait["stability"],
            per_trait["composed"],   per_trait["interview"],
        )

    logger.info(
        "Final training done. Best val MAE=%.5f (emotion_acc=%.4f) at epoch %d. Checkpoint: %s",
        best_mae, best_emo_acc, best_epoch, CHECKPOINT_PATH,
    )
    return model, best_mae, best_epoch, best_emo_acc


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """HPO → final training → FER2013 eval → save results JSON."""
    parser = argparse.ArgumentParser(description="Train Trial B NB-A2 (TrialBViT)")
    parser.add_argument("--rafdb",   type=Path, default=None)
    parser.add_argument("--fer2013", type=Path, default=None)
    parser.add_argument("--skip-hpo", action="store_true",
                        help="Skip Optuna HPO and reuse best params from the "
                             "existing results JSON (falls back to defaults)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    rafdb_root = args.rafdb or find_path(_DEFAULT_RAFDB_ROOTS, "RAF-DB")
    logger.info("RAF-DB root: %s", rafdb_root)

    train_loader, val_loader, class_weights = make_loaders(rafdb_root, BATCH_SIZE)
    logger.info("Emotion class weights: %s", [round(w, 3) for w in class_weights.tolist()])

    # ── Optuna HPO (or reuse stored params) ───────────────────────────────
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
            lambda t: optuna_objective(t, train_loader, val_loader, device, class_weights),
            n_trials=NUM_HPO_TRIALS,
        )
        best_params = study.best_params
        logger.info(
            "HPO complete. Best params: %s  (val_MAE=%.5f)", best_params, study.best_value
        )

    # ── Final 40-epoch training ────────────────────────────────────────────
    logger.info("Final training — %d epochs with %s", FINAL_EPOCHS, best_params)
    _, best_mae, best_epoch, best_emo_acc = final_train(
        best_params, train_loader, val_loader, device, class_weights
    )

    best_model = TrialBViT(dropout=best_params["dropout"]).to(device)
    best_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    per_trait_final, _, emo_acc_final = evaluate(best_model, val_loader, device)

    # ── FER2013 cross-dataset eval (EVALUATION ONLY — never train on FER2013) ──
    fer2013_mae: Dict = {}
    try:
        fer2013_csv = args.fer2013 or find_path(_DEFAULT_FER2013_CSV, "FER2013")
        fer2013_ds  = FER2013Dataset(fer2013_csv)
        fer2013_loader = DataLoader(
            fer2013_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2,
        )
        fer2013_mae = cross_dataset_eval(
            best_model, fer2013_loader, device=device, trait_names=TRAITS_6
        )
        logger.info("FER2013 cross-dataset MAE: %s", fer2013_mae)
    except FileNotFoundError as exc:
        logger.warning("FER2013 not found — skipping: %s", exc)

    # ── Save results JSON ──────────────────────────────────────────────────
    results = {
        "trial":           "trial_b_nba",
        "best_epoch":      best_epoch,
        "best_val_mae":    best_mae,
        "emotion_accuracy": emo_acc_final,
        # Saved so inference can apply prior correction: weighted-CE training
        # tilts uncertain predictions toward rare classes; dividing the softmax
        # by these weights recovers the unbiased posterior.
        "emotion_class_weights": class_weights.tolist(),
        "per_trait_mae":   per_trait_final,
        "fer2013_mae":     fer2013_mae,
        "best_hpo_params": best_params,
        "final_epochs":    FINAL_EPOCHS,
        "hpo_trials":      0 if args.skip_hpo else NUM_HPO_TRIALS,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    logger.info("Results saved → %s", RESULTS_PATH)


if __name__ == "__main__":
    main()
