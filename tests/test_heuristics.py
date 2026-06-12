"""
Suite 1: Heuristic label mapping tests.

Tests that EMOTION_MAP, INTENSITY_SCALE, get_behavioral_scores(), and
get_trend_label() comply with every constraint in CLAUDE.md.
No external data required.
"""

import ast
import sys
from pathlib import Path

import pytest

# Ensure project root is importable regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.heuristic_map import (
    EMOTION_MAP,
    INTENSITY_SCALE,
    POSITIVE_EMOTIONS,
    NEGATIVE_EMOTIONS,
    NEUTRAL_EMOTIONS,
    get_behavioral_scores,
    get_trend_label,
)

EXPECTED_EMOTIONS = {
    "happy", "neutral", "fear", "angry", "sad", "disgust", "surprise", "calm"
}
EXPECTED_TRAIT_KEYS = {
    "confidence", "anxiety", "engagement", "stability", "composed", "interview"
}
EXPECTED_INTENSITY_KEYS = {"LO", "MD", "HI", "XX", "01", "02"}


# ---------------------------------------------------------------------------
# EMOTION_MAP structure
# ---------------------------------------------------------------------------

def test_emotion_map_completeness():
    """EMOTION_MAP must contain exactly the 8 required emotion entries."""
    assert set(EMOTION_MAP.keys()) == EXPECTED_EMOTIONS, (
        f"EMOTION_MAP keys mismatch.\n"
        f"  Missing : {EXPECTED_EMOTIONS - set(EMOTION_MAP.keys())}\n"
        f"  Extra   : {set(EMOTION_MAP.keys()) - EXPECTED_EMOTIONS}"
    )


def test_emotion_map_trait_keys():
    """Every emotion entry must have exactly 6 trait sub-keys."""
    for emotion, scores in EMOTION_MAP.items():
        assert set(scores.keys()) == EXPECTED_TRAIT_KEYS, (
            f"'{emotion}' has wrong trait keys.\n"
            f"  Missing : {EXPECTED_TRAIT_KEYS - set(scores.keys())}\n"
            f"  Extra   : {set(scores.keys()) - EXPECTED_TRAIT_KEYS}"
        )


def test_emotion_map_value_range():
    """All base scores in EMOTION_MAP must be floats in [0.0, 1.0]."""
    for emotion, scores in EMOTION_MAP.items():
        for trait, val in scores.items():
            assert isinstance(val, float), (
                f"EMOTION_MAP['{emotion}']['{trait}'] is {type(val)}, expected float"
            )
            assert 0.0 <= val <= 1.0, (
                f"EMOTION_MAP['{emotion}']['{trait}'] = {val} not in [0.0, 1.0]"
            )


# ---------------------------------------------------------------------------
# INTENSITY_SCALE structure
# ---------------------------------------------------------------------------

def test_intensity_scale_keys():
    """INTENSITY_SCALE must have exactly the 6 required keys."""
    assert set(INTENSITY_SCALE.keys()) == EXPECTED_INTENSITY_KEYS, (
        f"INTENSITY_SCALE keys mismatch.\n"
        f"  Missing : {EXPECTED_INTENSITY_KEYS - set(INTENSITY_SCALE.keys())}\n"
        f"  Extra   : {set(INTENSITY_SCALE.keys()) - EXPECTED_INTENSITY_KEYS}"
    )


def test_intensity_scale_values_are_positive():
    """All INTENSITY_SCALE multipliers must be positive floats."""
    for code, scale in INTENSITY_SCALE.items():
        assert isinstance(scale, float), (
            f"INTENSITY_SCALE['{code}'] is {type(scale)}, expected float"
        )
        assert scale > 0.0, f"INTENSITY_SCALE['{code}'] = {scale} must be > 0"


# ---------------------------------------------------------------------------
# get_behavioral_scores()
# ---------------------------------------------------------------------------

def test_get_behavioral_scores_returns_dict():
    """get_behavioral_scores() must return a dict (not a list or tensor)."""
    result = get_behavioral_scores("happy", "MD")
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"


def test_get_behavioral_scores_has_six_traits():
    """get_behavioral_scores() must return exactly 6 trait keys."""
    result = get_behavioral_scores("calm", "HI")
    assert len(result) == 6, f"Expected 6 traits, got {len(result)}: {list(result)}"
    assert set(result.keys()) == EXPECTED_TRAIT_KEYS


def test_get_behavioral_scores_clamping():
    """All returned scores must be clamped to [0.0, 1.0] for every combination."""
    for emotion in EMOTION_MAP:
        for intensity in INTENSITY_SCALE:
            scores = get_behavioral_scores(emotion, intensity)
            for trait, val in scores.items():
                assert 0.0 <= val <= 1.0, (
                    f"Score out of range: {emotion}/{intensity}/{trait} = {val}"
                )


def test_get_behavioral_scores_multiplicative_scaling():
    """Intensity scaling must be multiplicative (HI > MD ≥ LO for non-zero base)."""
    emotion = "happy"  # all base scores > 0
    lo = get_behavioral_scores(emotion, "LO")
    md = get_behavioral_scores(emotion, "MD")
    hi = get_behavioral_scores(emotion, "HI")

    for trait in lo:
        # After clamping, HI ≥ MD ≥ LO (when not capped at 1.0)
        assert hi[trait] >= md[trait] >= lo[trait], (
            f"Scaling order violated for {emotion}/{trait}: "
            f"HI={hi[trait]}, MD={md[trait]}, LO={lo[trait]}"
        )


def test_get_behavioral_scores_unknown_emotion_raises():
    """get_behavioral_scores() must raise KeyError for unknown emotion."""
    with pytest.raises(KeyError):
        get_behavioral_scores("bored", "MD")


def test_get_behavioral_scores_unknown_intensity_raises():
    """get_behavioral_scores() must raise KeyError for unknown intensity."""
    with pytest.raises(KeyError):
        get_behavioral_scores("happy", "EXTREME")


# ---------------------------------------------------------------------------
# get_trend_label()
# ---------------------------------------------------------------------------

def test_get_trend_label_valid_range():
    """get_trend_label() must return only 0, 1, or 2 for all valid inputs."""
    valid = {0, 1, 2}
    for emotion in EMOTION_MAP:
        for intensity in INTENSITY_SCALE:
            label = get_trend_label(emotion, intensity)
            assert isinstance(label, int), (
                f"Trend label is not int: got {type(label)} for {emotion}/{intensity}"
            )
            assert label in valid, (
                f"Trend label {label} not in {{0,1,2}} for {emotion}/{intensity}"
            )


def test_trend_label_positive_high_is_rising():
    """Positive emotions at high intensity must yield label 0 (rising)."""
    for emotion in POSITIVE_EMOTIONS:
        for intensity in ("HI", "02"):
            label = get_trend_label(emotion, intensity)
            assert label == 0, (
                f"Expected rising (0) for {emotion}/{intensity}, got {label}"
            )


def test_trend_label_negative_high_is_declining():
    """Negative emotions at high intensity must yield label 2 (declining)."""
    for emotion in NEGATIVE_EMOTIONS:
        for intensity in ("HI", "02"):
            label = get_trend_label(emotion, intensity)
            assert label == 2, (
                f"Expected declining (2) for {emotion}/{intensity}, got {label}"
            )


def test_trend_label_neutral_always_flat():
    """Neutral emotion must always yield label 1 (flat) regardless of intensity."""
    for intensity in INTENSITY_SCALE:
        label = get_trend_label("neutral", intensity)
        assert label == 1, (
            f"Expected flat (1) for neutral/{intensity}, got {label}"
        )


def test_trend_label_low_medium_intensity_is_flat():
    """LO, MD, XX, 01 intensities must yield flat (1) for all emotions."""
    flat_intensities = ("LO", "MD", "XX", "01")
    for emotion in EMOTION_MAP:
        for intensity in flat_intensities:
            label = get_trend_label(emotion, intensity)
            assert label == 1, (
                f"Expected flat (1) for {emotion}/{intensity}, got {label}"
            )


def test_trend_label_known_cases():
    """Spot-check specific TREND_RULES entries from CLAUDE.md."""
    cases = [
        ("happy",   "HI", 0),
        ("calm",    "HI", 0),
        ("surprise","HI", 0),
        ("happy",   "02", 0),
        ("calm",    "02", 0),
        ("neutral", "HI", 1),
        ("neutral", "LO", 1),
        ("angry",   "LO", 1),
        ("fear",    "MD", 1),
        ("fear",    "HI", 2),
        ("angry",   "HI", 2),
        ("sad",     "02", 2),
        ("disgust", "02", 2),
    ]
    for emotion, intensity, expected in cases:
        result = get_trend_label(emotion, intensity)
        assert result == expected, (
            f"get_trend_label({emotion!r}, {intensity!r}) = {result}, expected {expected}"
        )


def test_get_trend_label_returns_int_not_float():
    """get_trend_label() must return a Python int, not a float or numpy int."""
    label = get_trend_label("happy", "HI")
    assert type(label) is int, f"Expected int, got {type(label)}"


def test_get_trend_label_unknown_emotion_raises():
    """get_trend_label() must raise KeyError for unknown emotion."""
    with pytest.raises(KeyError):
        get_trend_label("bored", "MD")


def test_get_trend_label_unknown_intensity_raises():
    """get_trend_label() must raise KeyError for unknown intensity."""
    with pytest.raises(KeyError):
        get_trend_label("happy", "ULTRA")


# ---------------------------------------------------------------------------
# No external network calls in heuristic_map.py
# ---------------------------------------------------------------------------

def test_heuristic_map_no_external_api():
    """heuristic_map.py must not import networking or cloud-API libraries."""
    source_path = Path(__file__).resolve().parent.parent / "shared" / "heuristic_map.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    forbidden = {
        "requests", "httpx", "urllib", "boto3",
        "google", "azure", "deepface", "fer", "transformers",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in forbidden, (
                    f"heuristic_map.py imports forbidden module: '{alias.name}'"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top not in forbidden, (
                f"heuristic_map.py imports from forbidden module: '{node.module}'"
            )
