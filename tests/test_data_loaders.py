"""
Suite 2: Dataset loader tests.

Tests that cover:
  - Filename parsing (no data required — always run)
  - Emotion code coverage (no data required — always run)
  - Actor-aware split correctness (synthetic data — always run)
  - Sample shape / value-range checks (require data — skipped when absent)
  - FER2013 isolation from training scripts (pass trivially before Phase 2)

Tests that depend on real data are guarded with pytest.skip so that Phase 1
CI passes without datasets present.
"""

import ast
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.dataset_loader import (
    CREMAD_EMOTION_CODE,
    RAFDB_FOLDER_TO_EMOTION,
    RAVDESS_EMOTION_CODE,
    TRAITS_5,
    TRAITS_6,
    actor_aware_split,
    parse_cremad_filename,
    parse_ravdess_filename,
)
from shared.heuristic_map import EMOTION_MAP


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_data_root(*candidates: str) -> Path:
    """Return the first existing candidate path, or call pytest.skip."""
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    pytest.skip(f"Data not found at any of: {candidates}")


# ---------------------------------------------------------------------------
# Filename parsing — no real data required
# ---------------------------------------------------------------------------

class TestCREMADParsing:
    """CREMA-D filename parser tests."""

    def test_standard_filename(self):
        """Standard CREMA-D filename parses correctly."""
        actor_id, emotion, intensity = parse_cremad_filename("1001_IEO_ANG_HI.flv")
        assert actor_id == "1001", f"Expected '1001', got '{actor_id}'"
        assert emotion == "angry", f"Expected 'angry', got '{emotion}'"
        assert intensity == "HI", f"Expected 'HI', got '{intensity}'"

    def test_actor_id_from_first_segment(self):
        """Actor ID must be the first underscore-separated segment."""
        actor_id, _, _ = parse_cremad_filename("1091_TIE_SAD_MD.flv")
        assert actor_id == "1091"

    def test_all_emotion_codes_parse(self):
        """All CREMA-D emotion codes should parse without error."""
        codes = {"ANG": "angry", "DIS": "disgust", "FEA": "fear",
                 "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
        for code, expected_emotion in codes.items():
            _, emotion, _ = parse_cremad_filename(f"1001_IEO_{code}_HI.flv")
            assert emotion == expected_emotion, (
                f"Code {code} mapped to '{emotion}', expected '{expected_emotion}'"
            )

    def test_all_intensity_levels_parse(self):
        """All CREMA-D intensity levels should pass through unchanged."""
        for level in ("LO", "MD", "HI", "XX"):
            _, _, intensity = parse_cremad_filename(f"1001_IEO_ANG_{level}.flv")
            assert intensity == level

    def test_invalid_filename_raises(self):
        """Fewer than 4 underscore-segments must raise ValueError."""
        with pytest.raises(ValueError):
            parse_cremad_filename("invalid.flv")

    def test_unknown_emotion_code_raises(self):
        """Unrecognised emotion code must raise ValueError."""
        with pytest.raises(ValueError):
            parse_cremad_filename("1001_IEO_JOY_HI.flv")

    def test_path_input_works(self):
        """Parser accepts a full path, not just a basename."""
        actor_id, emotion, intensity = parse_cremad_filename(
            "/data/crema-d/1001_IEO_ANG_HI.flv"
        )
        assert actor_id == "1001"
        assert emotion == "angry"
        assert intensity == "HI"


class TestRAVDESSParsing:
    """RAVDESS filename parser tests."""

    def test_standard_filename(self):
        """Standard RAVDESS filename (7 dash-separated fields) parses correctly."""
        actor_id, emotion, intensity = parse_ravdess_filename(
            "02-01-06-01-02-01-12.mp4"
        )
        assert actor_id == "12", f"Expected '12', got '{actor_id}'"
        assert emotion == "fear", f"Expected 'fear', got '{emotion}'"
        assert intensity == "01", f"Expected '01', got '{intensity}'"

    def test_actor_id_from_last_segment(self):
        """Actor ID must come from the last (AA) field."""
        actor_id, _, _ = parse_ravdess_filename("02-01-01-01-01-01-24.mp4")
        assert actor_id == "24"

    def test_emotion_field_mapping(self):
        """EE field must map to correct emotion names."""
        ravdess_cases = {
            "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
            "05": "angry",   "06": "fear", "07": "disgust", "08": "surprise",
        }
        for ee, expected in ravdess_cases.items():
            _, emotion, _ = parse_ravdess_filename(f"02-01-{ee}-01-01-01-01.mp4")
            assert emotion == expected, (
                f"EE='{ee}' → '{emotion}', expected '{expected}'"
            )

    def test_intensity_field_passthrough(self):
        """II field ('01' or '02') must pass through as the intensity code."""
        _, _, intensity = parse_ravdess_filename("02-01-03-01-01-01-05.mp4")
        assert intensity == "01"
        _, _, intensity = parse_ravdess_filename("02-01-03-02-01-01-05.mp4")
        assert intensity == "02"

    def test_wrong_field_count_raises(self):
        """Filenames with != 7 dash-separated fields must raise ValueError."""
        with pytest.raises(ValueError):
            parse_ravdess_filename("02-01-06-01.mp4")

    def test_unknown_emotion_code_raises(self):
        """EE code '09' is not valid in RAVDESS and must raise ValueError."""
        with pytest.raises(ValueError):
            parse_ravdess_filename("02-01-09-01-01-01-01.mp4")


# ---------------------------------------------------------------------------
# Emotion code coverage — no real data required
# ---------------------------------------------------------------------------

def test_cremad_emotion_codes_in_emotion_map():
    """Every CREMA-D emotion name must exist in EMOTION_MAP."""
    for code, emotion in CREMAD_EMOTION_CODE.items():
        assert emotion in EMOTION_MAP, (
            f"CREMA-D code '{code}' maps to '{emotion}' which is not in EMOTION_MAP"
        )


def test_ravdess_emotion_codes_in_emotion_map():
    """Every RAVDESS emotion name must exist in EMOTION_MAP."""
    for code, emotion in RAVDESS_EMOTION_CODE.items():
        assert emotion in EMOTION_MAP, (
            f"RAVDESS code '{code}' maps to '{emotion}' which is not in EMOTION_MAP"
        )


def test_rafdb_folder_mapping_is_correct():
    """RAF-DB folder numbers must map to the exact emotions specified in CLAUDE.md."""
    expected = {
        "1": "surprise", "2": "fear", "3": "disgust", "4": "happy",
        "5": "sad", "6": "angry", "7": "neutral",
    }
    assert RAFDB_FOLDER_TO_EMOTION == expected, (
        f"RAF-DB folder mapping differs from CLAUDE.md specification.\n"
        f"  Expected : {expected}\n"
        f"  Actual   : {RAFDB_FOLDER_TO_EMOTION}"
    )


def test_rafdb_folder_mapping_in_emotion_map():
    """Every RAF-DB emotion name must exist in EMOTION_MAP."""
    for folder, emotion in RAFDB_FOLDER_TO_EMOTION.items():
        assert emotion in EMOTION_MAP, (
            f"Folder '{folder}' maps to '{emotion}' which is not in EMOTION_MAP"
        )


def test_rafdb_folder_mapping_behavioral_sanity():
    """Happy confidence must exceed Fear confidence; Fear anxiety must exceed Happy."""
    from shared.heuristic_map import get_behavioral_scores

    happy_scores = get_behavioral_scores("happy", "MD")
    fear_scores = get_behavioral_scores("fear", "MD")

    assert happy_scores["confidence"] > fear_scores["confidence"], (
        f"Happy confidence ({happy_scores['confidence']}) should exceed "
        f"Fear confidence ({fear_scores['confidence']})"
    )
    assert fear_scores["anxiety"] > happy_scores["anxiety"], (
        f"Fear anxiety ({fear_scores['anxiety']}) should exceed "
        f"Happy anxiety ({happy_scores['anxiety']})"
    )


# ---------------------------------------------------------------------------
# Actor-aware split — synthetic data, no real data required
# ---------------------------------------------------------------------------

class TestActorAwareSplit:
    """Actor-aware split correctness using synthetic samples."""

    @staticmethod
    def _make_pairs(n_actors: int, samples_per_actor: int) -> List[Tuple[str, int]]:
        """Generate (actor_id, sample_index) pairs."""
        return [
            (str(a), a * samples_per_actor + s)
            for a in range(n_actors)
            for s in range(samples_per_actor)
        ]

    def test_no_actor_leakage(self):
        """No actor ID must appear in more than one partition."""
        pairs = self._make_pairs(n_actors=50, samples_per_actor=4)
        train, val, test = actor_aware_split(pairs)

        train_ids = {p[0] for p in train}
        val_ids   = {p[0] for p in val}
        test_ids  = {p[0] for p in test}

        assert len(train_ids & val_ids)  == 0, "Actor overlap: train ∩ val"
        assert len(train_ids & test_ids) == 0, "Actor overlap: train ∩ test"
        assert len(val_ids  & test_ids)  == 0, "Actor overlap: val ∩ test"

    def test_all_samples_present(self):
        """Every input sample must appear in exactly one partition."""
        pairs = self._make_pairs(n_actors=30, samples_per_actor=3)
        train, val, test = actor_aware_split(pairs)

        all_out = train + val + test
        assert len(all_out) == len(pairs), (
            f"Sample count mismatch: input={len(pairs)}, output={len(all_out)}"
        )

    def test_approximate_ratios_100_actors(self):
        """With 100 unique actors, split must yield exactly 80/10/10."""
        pairs = [(str(i), i) for i in range(100)]
        train, val, test = actor_aware_split(pairs)

        train_ids = {p[0] for p in train}
        val_ids   = {p[0] for p in val}
        test_ids  = {p[0] for p in test}

        assert len(train_ids) == 80, f"Expected 80 train actors, got {len(train_ids)}"
        assert len(val_ids)   == 10, f"Expected 10 val actors, got {len(val_ids)}"
        assert len(test_ids)  == 10, f"Expected 10 test actors, got {len(test_ids)}"

    def test_all_actors_accounted_for(self):
        """Union of all partitions must equal the complete set of actor IDs."""
        pairs = [(str(i), i) for i in range(40)]
        train, val, test = actor_aware_split(pairs)

        all_actors = {p[0] for p in train} | {p[0] for p in val} | {p[0] for p in test}
        input_actors = {p[0] for p in pairs}
        assert all_actors == input_actors

    def test_deterministic_with_same_seed(self):
        """Same seed must produce identical splits."""
        pairs = [(str(i), i) for i in range(50)]
        a = actor_aware_split(pairs, seed=7)
        b = actor_aware_split(pairs, seed=7)
        assert a == b

    def test_different_seeds_differ(self):
        """Different seeds should typically produce different splits."""
        pairs = [(str(i), i) for i in range(50)]
        a_train, _, _ = actor_aware_split(pairs, seed=1)
        b_train, _, _ = actor_aware_split(pairs, seed=99)
        # With 50 actors shuffled differently, train sets are very unlikely to match
        assert {p[0] for p in a_train} != {p[0] for p in b_train}

    def test_invalid_ratio_raises(self):
        """train_ratio + val_ratio > 1.0 must raise ValueError."""
        pairs = [(str(i), i) for i in range(20)]
        with pytest.raises(ValueError):
            actor_aware_split(pairs, train_ratio=0.7, val_ratio=0.4)

    def test_single_actor_goes_to_train(self):
        """Edge case: a single actor should end up in the train set."""
        pairs = [("001", 0), ("001", 1)]
        train, val, test = actor_aware_split(pairs)
        assert len(train) == 2
        assert len(val) == 0
        assert len(test) == 0


# ---------------------------------------------------------------------------
# FER2013 isolation — checks training scripts (skips gracefully pre-Phase-2)
# ---------------------------------------------------------------------------

def test_fer2013_not_in_training():
    """FER2013Dataset must not appear inside gradient-computing training functions.

    FER2013Dataset IS allowed in evaluation sections (e.g. cross_dataset_eval calls
    in main()).  The constraint is that FER2013 must never be used for gradient
    updates — it is a generalisation test dataset only (CLAUDE.md).

    Checked functions: train_epoch, train_one_epoch, final_train, optuna_objective.
    These are the only functions where backward() and optimizer.step() occur.
    """
    # Functions whose bodies must never reference FER2013Dataset
    TRAINING_FUNC_NAMES: frozenset = frozenset({
        "train_epoch", "train_one_epoch", "final_train", "optuna_objective",
    })

    project_root = Path(__file__).resolve().parents[1]
    training_files = (
        list(project_root.rglob("train_nba.py"))
        + list(project_root.rglob("train_nbb.py"))
    )

    if not training_files:
        # Phase 1: no training scripts exist yet — pass trivially
        return

    for filepath in training_files:
        source = filepath.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            pytest.fail(f"Syntax error in {filepath}: {exc}")

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name not in TRAINING_FUNC_NAMES:
                continue
            # FER2013Dataset must not appear inside a training function
            for child in ast.walk(node):
                if isinstance(child, ast.Name) and child.id == "FER2013Dataset":
                    pytest.fail(
                        f"FER2013Dataset used inside training function "
                        f"'{node.name}' in {filepath}"
                    )
                if isinstance(child, ast.Attribute) and child.attr == "FER2013Dataset":
                    pytest.fail(
                        f"FER2013Dataset used inside training function "
                        f"'{node.name}' in {filepath}"
                    )


# ---------------------------------------------------------------------------
# Data-dependent tests — skipped when datasets are not present
# ---------------------------------------------------------------------------

def test_rafdb_sample_shapes():
    """RAF-DB samples must yield image (3,224,224) and label (6,) tensors."""
    from shared.dataset_loader import RAFDBDataset

    root = _find_data_root(
        "data/raf-db/DATASET/train", "data/RAF-DB/DATASET/train",
        "data/raf-db", "data/RAF-DB", "data/raf_db",
        "datasets/raf-db", "datasets/RAF-DB",
    )
    dataset = RAFDBDataset(root)
    assert len(dataset) > 0, "RAF-DB dataset loaded but is empty"

    import torch

    for i in range(min(10, len(dataset))):
        img, label = dataset[i]
        assert img.shape == (3, 224, 224), (
            f"Sample {i}: image shape {img.shape} ≠ (3, 224, 224)"
        )
        assert label.shape == (6,), (
            f"Sample {i}: label shape {label.shape} ≠ (6,)"
        )
        assert float(label.min()) >= 0.0 and float(label.max()) <= 1.0, (
            f"Sample {i}: label values out of [0,1]: "
            f"min={label.min():.4f}, max={label.max():.4f}"
        )


def test_cremad_frame_count():
    """CREMA-D clips must yield exactly 8 RGB frames of shape (8, 3, 224, 224)."""
    from shared.dataset_loader import CREMADDataset

    root = _find_data_root(
        "data/crema-d", "data/CREMA-D", "data/crema_d",
        "datasets/crema-d",
    )
    dataset = CREMADDataset(root)
    assert len(dataset) > 0, "CREMA-D dataset loaded but is empty"

    for i in range(min(5, len(dataset))):
        frames, scores, trend = dataset[i]
        assert frames.shape == (8, 3, 224, 224), (
            f"Clip {i}: frame tensor shape {frames.shape} ≠ (8, 3, 224, 224)"
        )
        assert float(frames.min()) >= 0.0 and float(frames.max()) <= 1.0, (
            f"Clip {i}: pixel values out of [0,1]: "
            f"min={frames.min():.4f}, max={frames.max():.4f}"
        )
        assert scores.shape == (5,), (
            f"Clip {i}: scores shape {scores.shape} ≠ (5,)"
        )
        assert isinstance(trend, int), (
            f"Clip {i}: trend label type {type(trend)} is not int"
        )
        assert trend in {0, 1, 2}, (
            f"Clip {i}: trend label {trend} not in {{0, 1, 2}}"
        )


def test_actor_aware_split_no_leakage_cremad():
    """Actor-aware split on real CREMA-D must show zero cross-partition overlap."""
    from shared.dataset_loader import CREMADDataset

    root = _find_data_root(
        "data/crema-d", "data/CREMA-D", "datasets/crema-d",
    )
    dataset = CREMADDataset(root)
    pairs = dataset.get_actor_sample_pairs()
    assert len(pairs) > 0

    train, val, test = actor_aware_split(pairs)

    train_ids = {p[0] for p in train}
    val_ids   = {p[0] for p in val}
    test_ids  = {p[0] for p in test}

    assert len(train_ids & val_ids)  == 0, "Actor leakage: train ∩ val"
    assert len(train_ids & test_ids) == 0, "Actor leakage: train ∩ test"
    assert len(val_ids  & test_ids)  == 0, "Actor leakage: val ∩ test"
