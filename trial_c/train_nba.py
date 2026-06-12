"""
Trial C NB-A3 training script — two-phase transfer-learning fine-tune.

Phase 1: backbone frozen, heads only (PHASE1_EPOCHS, lr=HEAD_LR).
Phase 2: layer4 unfrozen, cosine-annealed lr=FINETUNE_LR for the rest.

No Optuna HPO: transfer learning from ImageNet is robust to the small
hyperparameter ranges searched in trials A/B; the standard two-phase schedule
(frozen warm-up, then partial unfreeze) is used instead.

Loss = L1(scores, labels) + EMOTION_LOSS_WEIGHT × class-weighted CE(emotion).
Evaluates on FER2013 (folder layout, TEST ONLY) for cross-dataset
generalisation. Saves best checkpoint and results JSON including the
emotion class weights used for inference-time prior correction.

Usage (from project root):
    python trial_c/train_nba.py [--rafdb PATH] [--fer2013 PATH]
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.dataset_loader import (
    EMOTION_CLASSES,
    FER2013FolderDataset,
    RAFDBDataset,
    _TRAIN_IMAGE_TRANSFORM,
)
from shared.metrics import cross_dataset_eval, mean_absolute_error_per_trait
from trial_c.model_nba import TrialCResNet

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRAITS_6: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed", "interview"
]
PHASE1_EPOCHS:  int   = 5      # heads only, backbone frozen
PHASE2_EPOCHS:  int   = 25     # layer4 unfrozen
HEAD_LR:        float = 1e-3
FINETUNE_LR:    float = 1e-4
DROPOUT:        float = 0.3
BATCH_SIZE:     int   = 64
VAL_FRACTION:   float = 0.15
EMOTION_LOSS_WEIGHT: float = 1.0
OUTPUTS_DIR:    Path  = Path("outputs")
CHECKPOINT_PATH: Path = OUTPUTS_DIR / "trial_c_nba_best.pth"
RESULTS_PATH:    Path = OUTPUTS_DIR / "trial_c_nba_results.json"

_DEFAULT_RAFDB_ROOTS: List[Path] = [
    Path("data/raf-db/DATASET/train"), Path("data/RAF-DB/DATASET/train"),
    Path("data/raf-db"), Path("data/RAF-DB"),
]
_DEFAULT_FER2013_ROOTS: List[Path] = [
    Path("data/fer2013"), Path("data/FER2013"),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("trial_c.train_nba")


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


def make_loaders(
    rafdb_root: Path,
    batch_size: int,
    val_fraction: float = VAL_FRACTION,
) -> Tuple[DataLoader, DataLoader, torch.Tensor]:
    """
    Build train/val DataLoaders and emotion class weights from RAF-DB.

    Training split uses strong augmentation; validation uses plain resize.
    Index split matches a ``random_split(..., seed=42)`` call. Both loaders
    yield (image, label_6, emotion_idx) triples.

    Returns:
        Tuple (train_loader, val_loader, emotion_class_weights).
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

    counts = torch.zeros(len(EMOTION_CLASSES), dtype=torch.float32)
    for idx in train_indices:
        _, emotion = train_full.samples[idx]
        counts[EMOTION_CLASSES.index(emotion)] += 1
    class_weights = counts.sum() / (len(EMOTION_CLASSES) * counts.clamp(min=1))

    train_loader = DataLoader(
        Subset(train_full, train_indices), batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(val_full, val_indices), batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
    )
    logger.info("RAF-DB split: %d train / %d val | class counts: %s",
                n_train, n_val, counts.tolist())
    return train_loader, val_loader, class_weights


def train_epoch(
    model: TrialCResNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    emotion_criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one training epoch; return mean combined loss."""
    model.train()
    total_loss = 0.0
    n_samples  = 0
    for images, labels, emotions in loader:
        images, labels = images.to(device), labels.to(device)
        emotions = emotions.to(device)
        optimizer.zero_grad()
        preds, emotion_logits = model.forward_with_emotion(images)
        loss = criterion(preds, labels) \
            + EMOTION_LOSS_WEIGHT * emotion_criterion(emotion_logits, emotions)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        n_samples  += images.size(0)
    return total_loss / n_samples


def evaluate(
    model: TrialCResNet,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], float, float]:
    """Validation pass; return per-trait MAE dict, mean MAE, emotion accuracy."""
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
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Two-phase fine-tune → FER2013 eval → save results JSON."""
    parser = argparse.ArgumentParser(description="Train Trial C NB-A3 (TrialCResNet)")
    parser.add_argument("--rafdb",   type=Path, default=None)
    parser.add_argument("--fer2013", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    rafdb_root = args.rafdb or find_path(_DEFAULT_RAFDB_ROOTS, "RAF-DB")
    logger.info("RAF-DB root: %s", rafdb_root)

    train_loader, val_loader, class_weights = make_loaders(rafdb_root, BATCH_SIZE)
    logger.info("Emotion class weights: %s",
                [round(w, 3) for w in class_weights.tolist()])

    model = TrialCResNet(dropout=DROPOUT, pretrained=True).to(device)
    criterion = nn.L1Loss()
    emotion_criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    best_mae    = float("inf")
    best_epoch  = 0
    best_emo_acc = 0.0
    total_epochs = PHASE1_EPOCHS + PHASE2_EPOCHS

    # ── Phase 1: heads only ────────────────────────────────────────────────
    model.set_backbone_trainable(stages=())
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=HEAD_LR
    )
    logger.info("Phase 1 — heads only, %d epochs, lr=%g", PHASE1_EPOCHS, HEAD_LR)

    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
    for epoch in range(1, total_epochs + 1):
        if epoch == PHASE1_EPOCHS + 1:
            # ── Phase 2: unfreeze layer4 ──────────────────────────────────
            model.set_backbone_trainable(stages=("layer4",))
            optimizer = torch.optim.Adam(
                [p for p in model.parameters() if p.requires_grad], lr=FINETUNE_LR
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=PHASE2_EPOCHS
            )
            logger.info("Phase 2 — layer4 unfrozen, %d epochs, lr=%g",
                        PHASE2_EPOCHS, FINETUNE_LR)

        t_loss = train_epoch(model, train_loader, optimizer, criterion,
                             emotion_criterion, device)
        per_trait, mean_mae, emo_acc = evaluate(model, val_loader, device)
        if scheduler is not None:
            scheduler.step()

        if mean_mae < best_mae:
            best_mae    = mean_mae
            best_epoch  = epoch
            best_emo_acc = emo_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)

        logger.info(
            "Epoch %02d/%02d | train_loss=%.5f | val_MAE_mean=%.5f | "
            "emotion_acc=%.4f | "
            "confidence=%.4f anxiety=%.4f engagement=%.4f "
            "stability=%.4f composed=%.4f interview=%.4f",
            epoch, total_epochs, t_loss, mean_mae, emo_acc,
            per_trait["confidence"], per_trait["anxiety"],
            per_trait["engagement"], per_trait["stability"],
            per_trait["composed"],   per_trait["interview"],
        )

    logger.info(
        "Training complete. Best val MAE=%.5f (emotion_acc=%.4f) at epoch %d.",
        best_mae, best_emo_acc, best_epoch,
    )

    # Reload best checkpoint for final eval
    best_model = TrialCResNet(dropout=DROPOUT, pretrained=False).to(device)
    best_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    per_trait_final, _, emo_acc_final = evaluate(best_model, val_loader, device)

    # ── FER2013 cross-dataset eval (TEST ONLY — never train on FER2013) ───
    fer2013_mae: Dict = {}
    try:
        fer_root = args.fer2013 or find_path(_DEFAULT_FER2013_ROOTS, "FER2013")
        fer_ds = FER2013FolderDataset(fer_root, split="test")
        fer_loader = DataLoader(fer_ds, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=2)
        fer2013_mae = cross_dataset_eval(
            best_model, fer_loader, device=device, trait_names=TRAITS_6
        )
        logger.info("FER2013 cross-dataset MAE: %s", fer2013_mae)
    except FileNotFoundError as exc:
        logger.warning("FER2013 not found — skipping: %s", exc)

    results = {
        "trial":            "trial_c_nba",
        "best_epoch":       best_epoch,
        "best_val_mae":     best_mae,
        "emotion_accuracy": emo_acc_final,
        # Saved so inference can apply prior correction (see service)
        "emotion_class_weights": class_weights.tolist(),
        "per_trait_mae":    per_trait_final,
        "fer2013_mae":      fer2013_mae,
        "best_hpo_params":  {"lr": FINETUNE_LR, "dropout": DROPOUT},
        "final_epochs":     total_epochs,
        "hpo_trials":       0,
        "pretrained":       "ResNet18_Weights.IMAGENET1K_V1 (user-authorized exemption)",
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    logger.info("Results saved → %s", RESULTS_PATH)


if __name__ == "__main__":
    main()
