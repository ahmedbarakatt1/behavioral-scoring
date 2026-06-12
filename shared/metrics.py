"""
Evaluation metrics for EraMatch Behavioral AI.

Provides per-trait MAE, trend accuracy, and cross-dataset generalisation
evaluation (FER2013 only — never used for training).
"""

import logging
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

# Canonical trait orderings shared with dataset_loader
TRAITS_6: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed", "interview"
]
TRAITS_5: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed"
]


def mean_absolute_error_per_trait(
    preds: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    trait_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute mean absolute error for each behavioural trait independently.

    Args:
        preds:       Predicted values, shape (N, num_traits).
        targets:     Ground-truth values, shape (N, num_traits).
        trait_names: Ordered list of trait names whose length must equal
                     ``num_traits``.  Defaults to TRAITS_5 (5-trait list).

    Returns:
        Dict mapping each trait name to its MAE float.

    Raises:
        ValueError: If shapes are incompatible or length of ``trait_names``
                    does not match the number of columns in ``preds``.
    """
    if trait_names is None:
        trait_names = TRAITS_5

    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    preds = np.asarray(preds, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)

    if preds.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch: preds {preds.shape} vs targets {targets.shape}"
        )
    if preds.ndim != 2:
        raise ValueError(
            f"Expected 2-D arrays (N, num_traits), got shape {preds.shape}"
        )
    if preds.shape[1] != len(trait_names):
        raise ValueError(
            f"Column count {preds.shape[1]} does not match "
            f"len(trait_names)={len(trait_names)}"
        )

    mae_per_col = np.abs(preds - targets).mean(axis=0)
    return {name: float(mae_per_col[i]) for i, name in enumerate(trait_names)}


def trend_accuracy(
    pred_labels: Union[torch.Tensor, np.ndarray, List[int]],
    true_labels: Union[torch.Tensor, np.ndarray, List[int]],
) -> float:
    """
    Compute classification accuracy for engagement-trend labels.

    Args:
        pred_labels: Predicted trend class indices (0, 1, or 2).
        true_labels: Ground-truth trend class indices.

    Returns:
        Fraction of correctly predicted labels in [0.0, 1.0].

    Raises:
        ValueError: If the inputs are empty or have mismatched lengths.
    """
    if isinstance(pred_labels, torch.Tensor):
        pred_labels = pred_labels.detach().cpu().numpy()
    if isinstance(true_labels, torch.Tensor):
        true_labels = true_labels.detach().cpu().numpy()

    pred_arr = np.asarray(pred_labels)
    true_arr = np.asarray(true_labels)

    if pred_arr.size == 0:
        raise ValueError("Received empty arrays for trend_accuracy")
    if pred_arr.shape != true_arr.shape:
        raise ValueError(
            f"Shape mismatch: pred {pred_arr.shape} vs true {true_arr.shape}"
        )

    return float(np.mean(pred_arr == true_arr))


def cross_dataset_eval(
    model: nn.Module,
    fer2013_loader: DataLoader,
    device: Optional[torch.device] = None,
    trait_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Evaluate a trained model on FER2013 for generalisation testing.

    This function is FOR EVALUATION ONLY.  FER2013 must never be used during
    training.  Call this after loading the best checkpoint, not last-epoch weights.

    Args:
        model:          Trained PyTorch model that returns a regression tensor of
                        shape (N, num_traits), or a tuple whose first element is
                        the regression tensor.
        fer2013_loader: DataLoader wrapping a FER2013Dataset instance.
        device:         Inference device.  Auto-detected from model parameters
                        when ``None``.
        trait_names:    Ordered trait names; defaults to TRAITS_6.

    Returns:
        Dict with per-trait MAE keyed by trait name plus ``"mean"`` for the
        aggregate.

    Raises:
        RuntimeError: If the loader yields no batches.
    """
    if trait_names is None:
        trait_names = TRAITS_6
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    model.eval()
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    with torch.no_grad():
        for images, labels in fer2013_loader:
            images = images.to(device)
            outputs = model(images)

            # Support models that return (regression_out, trend_out) tuples
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(
                labels.numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
            )

    if not all_preds:
        raise RuntimeError("fer2013_loader yielded no batches — check the dataset path")

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    # Trim trailing columns if model output width < trait_names length
    if preds.shape[1] < len(trait_names):
        trait_names = trait_names[: preds.shape[1]]

    per_trait = mean_absolute_error_per_trait(preds, targets, trait_names=trait_names)
    per_trait["mean"] = float(np.mean(list(per_trait.values())))

    logger.info(
        "Cross-dataset eval (FER2013) — mean MAE: %.4f  |  per-trait: %s",
        per_trait["mean"],
        {k: f"{v:.4f}" for k, v in per_trait.items() if k != "mean"},
    )
    return per_trait
