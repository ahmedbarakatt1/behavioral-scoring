"""
Suite 5: Post-training regression tests.

Validates that trained model results meet minimum quality thresholds.
All tests require the corresponding outputs/*.json files to exist;
they are skipped with a clear message when training has not yet been run.

Thresholds (from tester.md):
  trial_a_nba: best_val_mae < 0.20
  trial_b_nba: best_val_mae < 0.25
  trial_c_nba: best_val_mae < 0.12 (transfer learning — tighter bar)
  temporal NB-B: trend_accuracy > 0.40 (above random-chance 0.33 + margin)
  generalisation: fer2013_mae["mean"] < 4 × rafdb_mae (not more than 4× gap)
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OUTPUTS_DIR = Path("outputs")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_results(filename: str) -> Dict[str, Any]:
    """Load a results JSON file or skip if it does not exist."""
    path = OUTPUTS_DIR / filename
    if not path.exists():
        pytest.skip(
            f"Results file not found: {path}. "
            "Run the corresponding training script first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Trial A NB-A1 — TrialACNN on RAF-DB
# ---------------------------------------------------------------------------

class TestTrialANBA:
    """Regression tests for Trial A NB-A1 (TrialACNN)."""

    @pytest.fixture(scope="class")
    def results(self):
        return _load_results("trial_a_nba_results.json")

    def test_best_val_mae_below_threshold(self, results):
        """Best val MAE must be below 0.20."""
        mae = results["best_val_mae"]
        assert mae < 0.20, (
            f"Trial A NB-A best_val_mae = {mae:.5f}, expected < 0.20. "
            "Note: 0.07–0.12 is typical for a well-trained scratch model."
        )

    def test_results_contains_required_fields(self, results):
        """Results JSON must contain all required keys."""
        required = {
            "trial", "best_epoch", "best_val_mae", "per_trait_mae", "fer2013_mae",
            "best_hpo_params", "final_epochs", "hpo_trials",
        }
        missing = required - set(results.keys())
        assert not missing, f"Results JSON missing keys: {missing}"

    def test_per_trait_mae_has_6_traits(self, results):
        """per_trait_mae must contain all 6 trait names."""
        expected = {
            "confidence", "anxiety", "engagement", "stability", "composed", "interview"
        }
        actual = set(results["per_trait_mae"].keys())
        assert actual == expected, f"per_trait_mae keys: {actual} ≠ {expected}"

    def test_best_epoch_is_positive(self, results):
        """Best epoch must be a positive integer."""
        assert isinstance(results["best_epoch"], int)
        assert results["best_epoch"] >= 1

    def test_trial_name_correct(self, results):
        """Trial name must identify Trial A NB-A."""
        assert results["trial"] == "trial_a_nba", (
            f"Trial name '{results['trial']}' ≠ 'trial_a_nba'"
        )

    def test_per_trait_mae_values_in_range(self, results):
        """All per-trait MAE values must be finite and in [0, 1]."""
        for trait, val in results["per_trait_mae"].items():
            assert 0.0 <= val <= 1.0, (
                f"Trial A NB-A per_trait_mae['{trait}'] = {val:.5f} not in [0, 1]"
            )


# ---------------------------------------------------------------------------
# Trial B NB-A2 — TrialBViT on RAF-DB
# ---------------------------------------------------------------------------

class TestTrialBNBA:
    """Regression tests for Trial B NB-A2 (TrialBViT)."""

    @pytest.fixture(scope="class")
    def results(self):
        return _load_results("trial_b_nba_results.json")

    def test_best_val_mae_below_threshold(self, results):
        """Best val MAE must be below 0.25 (ViT from scratch needs more data)."""
        mae = results["best_val_mae"]
        assert mae < 0.25, (
            f"Trial B NB-A best_val_mae = {mae:.5f}, expected < 0.25."
        )

    def test_results_contains_required_fields(self, results):
        """Results JSON must contain all required keys."""
        required = {
            "trial", "best_epoch", "best_val_mae", "per_trait_mae", "fer2013_mae",
        }
        missing = required - set(results.keys())
        assert not missing, f"Missing keys: {missing}"

    def test_trial_name_correct(self, results):
        assert results["trial"] == "trial_b_nba"


# ---------------------------------------------------------------------------
# Trial C NB-A3 — TrialCResNet (ImageNet transfer) on RAF-DB
# ---------------------------------------------------------------------------

class TestTrialCNBA:
    """Regression tests for Trial C NB-A3 (TrialCResNet, transfer learning)."""

    @pytest.fixture(scope="class")
    def results(self):
        return _load_results("trial_c_nba_results.json")

    def test_best_val_mae_below_threshold(self, results):
        """Best val MAE must be below 0.12 — transfer learning holds a tighter bar."""
        mae = results["best_val_mae"]
        assert mae < 0.12, (
            f"Trial C NB-A best_val_mae = {mae:.5f}, expected < 0.12."
        )

    def test_emotion_accuracy_above_threshold(self, results):
        """7-class emotion accuracy must clearly beat chance (>0.60 expected)."""
        acc = results.get("emotion_accuracy")
        if acc is None:
            pytest.skip("emotion_accuracy not in trial_c_nba_results.json")
        assert acc > 0.60, (
            f"Trial C emotion_accuracy = {acc:.4f}, expected > 0.60"
        )

    def test_results_contains_required_fields(self, results):
        """Results JSON must contain all required keys."""
        required = {
            "trial", "best_epoch", "best_val_mae", "per_trait_mae", "fer2013_mae",
            "emotion_class_weights",
        }
        missing = required - set(results.keys())
        assert not missing, f"Missing keys: {missing}"

    def test_emotion_class_weights_shape(self, results):
        """Prior-correction weights must cover the 7 RAF-DB emotion classes."""
        weights = results["emotion_class_weights"]
        assert len(weights) == 7
        assert all(w > 0 for w in weights)

    def test_trial_name_correct(self, results):
        assert results["trial"] == "trial_c_nba"

    def test_per_trait_mae_values_in_range(self, results):
        """All per-trait MAE values must be finite and in [0, 1]."""
        for trait, val in results["per_trait_mae"].items():
            assert 0.0 <= val <= 1.0, (
                f"Trial C NB-A per_trait_mae['{trait}'] = {val:.5f} not in [0, 1]"
            )


# ---------------------------------------------------------------------------
# Temporal NB-B models — trend accuracy above chance
# ---------------------------------------------------------------------------

class TestTrendAccuracy:
    """Trend accuracy must exceed chance level (33% + margin = 40%)."""

    @pytest.mark.parametrize("fname,trial_label", [
        ("trial_a_nbb_results.json", "Trial A NB-B1"),
        ("trial_b_nbb_results.json", "Trial B NB-B2"),
        ("trial_c_nbb_results.json", "Trial C NB-B3"),
    ])
    def test_trend_accuracy_above_chance(self, fname: str, trial_label: str):
        """Trend accuracy must be > 0.40 for both NB-B models."""
        results = _load_results(fname)
        acc = results.get("trend_accuracy")
        if acc is None:
            pytest.skip(f"trend_accuracy not in {fname}")
        assert acc > 0.40, (
            f"{trial_label} trend_accuracy = {acc:.4f}, "
            "must exceed 0.40 (random baseline 0.33 + margin)"
        )


# ---------------------------------------------------------------------------
# Generalisation gap — FER2013 vs RAF-DB
# ---------------------------------------------------------------------------

class TestGeneralisationGap:
    """
    FER2013 MAE should be higher than RAF-DB val MAE (expected generalisation drop)
    but no more than 4× (beyond that indicates severe overfitting).
    """

    @pytest.mark.parametrize("trial", ["a", "b", "c"])
    def test_generalisation_gap_reasonable(self, trial: str):
        """FER2013 MAE must be in (rafdb_mae, 4 × rafdb_mae)."""
        results    = _load_results(f"trial_{trial}_nba_results.json")
        rafdb_mae  = results["best_val_mae"]
        fer_info   = results.get("fer2013_mae", {})
        fer2013_mae = fer_info.get("mean") if isinstance(fer_info, dict) else None

        if fer2013_mae is None:
            pytest.skip(f"fer2013_mae not in trial_{trial}_nba_results.json")

        assert fer2013_mae > rafdb_mae, (
            f"Trial {trial.upper()} FER2013 MAE ({fer2013_mae:.4f}) should be "
            f"higher than RAF-DB MAE ({rafdb_mae:.4f})"
        )
        ratio = fer2013_mae / rafdb_mae
        assert ratio < 4.0, (
            f"Trial {trial.upper()} generalisation gap is {ratio:.1f}× "
            f"(FER={fer2013_mae:.4f}, RAF-DB={rafdb_mae:.4f}) — possible overfitting"
        )


# ---------------------------------------------------------------------------
# Checkpoint files exist
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ckpt_name", [
    "trial_a_nba_best.pth",
    "trial_a_nbb_best.pth",
    "trial_b_nba_best.pth",
    "trial_b_nbb_best.pth",
    "trial_c_nba_best.pth",
    "trial_c_nbb_best.pth",
])
def test_checkpoint_exists(ckpt_name: str):
    """Each training run must produce a saved checkpoint file."""
    path = OUTPUTS_DIR / ckpt_name
    if not path.exists():
        pytest.skip(f"Checkpoint not found: {path} — run training first.")
    assert path.stat().st_size > 0, f"Checkpoint file is empty: {path}"


# ---------------------------------------------------------------------------
# NB-B results contain trend_accuracy field
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fname", [
    "trial_a_nbb_results.json",
    "trial_b_nbb_results.json",
    "trial_c_nbb_results.json",
])
def test_nbb_results_has_trend_accuracy(fname: str):
    """NB-B results JSON must include trend_accuracy key."""
    results = _load_results(fname)
    assert "trend_accuracy" in results, (
        f"{fname} is missing 'trend_accuracy' key"
    )
    assert 0.0 <= results["trend_accuracy"] <= 1.0
