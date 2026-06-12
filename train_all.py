"""
Master training pipeline — runs all 6 training scripts in sequence.
Skips any step whose output checkpoint already exists.

Order:
  1. trial_a/train_nba.py  (CNN              — produces trial_a_nba_best.pth)
  2. trial_b/train_nba.py  (ViT              — produces trial_b_nba_best.pth)
  3. trial_c/train_nba.py  (ResNet transfer  — produces trial_c_nba_best.pth)
  4. trial_a/train_nbb.py  (Transformer, needs step 1 checkpoint)
  5. trial_b/train_nbb.py  (BiLSTM,      needs step 2 checkpoint)
  6. trial_c/train_nbb.py  (Transformer, needs step 3 checkpoint)

Run from project root:
    python train_all.py
"""

import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] train_all: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train_all")

SCRIPTS = [
    ("Trial A NB-A (CNN)",             "trial_a/train_nba.py",  "outputs/train_a_nba.log",  "outputs/trial_a_nba_best.pth"),
    ("Trial B NB-A (ViT)",             "trial_b/train_nba.py",  "outputs/train_b_nba.log",  "outputs/trial_b_nba_best.pth"),
    ("Trial C NB-A (ResNet transfer)", "trial_c/train_nba.py",  "outputs/train_c_nba.log",  "outputs/trial_c_nba_best.pth"),
    ("Trial A NB-B (Transformer)",     "trial_a/train_nbb.py",  "outputs/train_a_nbb.log",  "outputs/trial_a_nbb_best.pth"),
    ("Trial B NB-B (BiLSTM)",          "trial_b/train_nbb.py",  "outputs/train_b_nbb.log",  "outputs/trial_b_nbb_best.pth"),
    ("Trial C NB-B (Transformer)",     "trial_c/train_nbb.py",  "outputs/train_c_nbb.log",  "outputs/trial_c_nbb_best.pth"),
]

Path("outputs").mkdir(exist_ok=True)

for label, script, log_path, checkpoint in SCRIPTS:
    logger.info("=" * 60)

    if Path(checkpoint).exists():
        logger.info("SKIP: %s — checkpoint already exists (%s)", label, checkpoint)
        continue

    logger.info("Starting: %s  (%s)", label, script)
    logger.info("Log: %s", log_path)

    with open(log_path, "w") as log_f:
        result = subprocess.run(
            [sys.executable, script],
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )

    if result.returncode != 0:
        logger.error("FAILED: %s returned exit code %d", script, result.returncode)
        logger.error("See %s for details.", log_path)
        sys.exit(result.returncode)

    logger.info("DONE: %s", label)

logger.info("=" * 60)
logger.info("All training runs complete.")
