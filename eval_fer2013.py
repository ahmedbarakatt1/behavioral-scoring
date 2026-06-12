"""
Standalone FER2013 cross-dataset evaluation.

Loads the best NB-A1 (TrialACNN), NB-A2 (TrialBViT) and NB-A3 (TrialCResNet)
checkpoints, evaluates each on the FER2013 test-split folder layout, and writes
the resulting per-trait MAE back into the corresponding results JSON files.

Requires the folder-based FER2013 layout:
    data/fer2013/test/{angry,disgust,fear,happy,neutral,sad,surprise}/*.jpg

Usage (from project root):
    python eval_fer2013.py [--fer2013 PATH]
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared.dataset_loader import FER2013FolderDataset
from shared.metrics import cross_dataset_eval
from trial_a.model_nba import TrialACNN
from trial_b.model_nba import TrialBViT
from trial_c.model_nba import TrialCResNet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("eval_fer2013")

OUTPUTS_DIR = Path("outputs")
BATCH_SIZE  = 64
TRAITS_6: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed", "interview"
]

_DEFAULT_FER2013_ROOTS: List[Path] = [
    Path("data/fer2013"),
    Path("data/FER2013"),
    Path("datasets/fer2013"),
]


def find_fer2013(override: Path = None) -> Path:
    """Return the FER2013 root that contains a 'test' subdirectory."""
    candidates = [override] if override else _DEFAULT_FER2013_ROOTS
    for p in candidates:
        if p and (p / "test").exists():
            return p
    raise FileNotFoundError(
        "FER2013 folder layout not found. "
        f"Tried: {[str(c) for c in candidates]}. "
        "Expected: data/fer2013/test/{angry,disgust,...}/*.jpg"
    )


def eval_model(
    model: torch.nn.Module,
    fer2013_root: Path,
    device: torch.device,
    label: str,
) -> Dict[str, float]:
    """Run cross-dataset eval and return per-trait MAE dict (including 'mean')."""
    ds = FER2013FolderDataset(fer2013_root, split="test")
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    mae = cross_dataset_eval(model, loader, device=device, trait_names=TRAITS_6)
    logger.info(
        "%s — FER2013 mean MAE: %.4f | per-trait: %s",
        label,
        mae["mean"],
        {k: f"{v:.4f}" for k, v in mae.items() if k != "mean"},
    )
    return mae


def update_results_json(json_path: Path, fer2013_mae: Dict[str, float]) -> None:
    """Overwrite the fer2013_mae field in an existing results JSON file."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["fer2013_mae"] = fer2013_mae
    json_path.write_text(json.dumps(data, indent=2))
    logger.info("Updated %s with FER2013 MAE.", json_path)


def main() -> None:
    """Evaluate all NB-A models on FER2013 and update their results JSONs."""
    parser = argparse.ArgumentParser(
        description="FER2013 cross-dataset evaluation for NB-A1, NB-A2 and NB-A3"
    )
    parser.add_argument(
        "--fer2013", type=Path, default=None,
        help="Path to FER2013 root directory (containing 'test/' subdirectory)",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    fer2013_root = find_fer2013(args.fer2013)
    logger.info("FER2013 root: %s", fer2013_root)

    # (label, checkpoint, results JSON, model factory)
    trials = [
        ("Trial A NB-A1 (TrialACNN)",
         "trial_a_nba_best.pth", "trial_a_nba_results.json", TrialACNN),
        ("Trial B NB-A2 (TrialBViT)",
         "trial_b_nba_best.pth", "trial_b_nba_results.json", TrialBViT),
        ("Trial C NB-A3 (TrialCResNet)",
         "trial_c_nba_best.pth", "trial_c_nba_results.json",
         lambda: TrialCResNet(pretrained=False)),
    ]

    summary = []
    for label, ckpt_name, json_name, factory in trials:
        ckpt = OUTPUTS_DIR / ckpt_name
        json_path = OUTPUTS_DIR / json_name
        if not ckpt.exists() or not json_path.exists():
            logger.warning("Skipping %s — missing %s or %s", label, ckpt, json_path)
            continue

        logger.info("Loading %s from %s", label, ckpt)
        model = factory()
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.to(device).eval()
        mae = eval_model(model, fer2013_root, device, label)
        update_results_json(json_path, mae)
        summary.append((label, mae["mean"]))

    if not summary:
        logger.error("No trained models found — run training first.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("FER2013 Generalisation Summary")
    print("=" * 60)
    for label, mean_mae in summary:
        print(f"  {label:<32} mean MAE: {mean_mae:.4f}")
    best = min(summary, key=lambda s: s[1])
    print(f"  Better OOD generalisation: {best[0]}")
    print("=" * 60)


if __name__ == "__main__":
    main()
