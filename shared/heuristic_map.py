"""
Heuristic label mapping for EraMatch Behavioral AI.

Converts emotion category labels and intensity codes into continuous behavioral
score vectors using psychology-informed proxy rules.

References:
  Kim & Jo (2020) A-Situ, Scientific Reports.
  Ekman (1992) An argument for basic emotions, Cognition & Emotion.
"""

from typing import Dict

# ---------------------------------------------------------------------------
# Core mapping tables — must match CLAUDE.md exactly
# ---------------------------------------------------------------------------

EMOTION_MAP: Dict[str, Dict[str, float]] = {
    "happy":   {"confidence": 0.8, "anxiety": 0.1, "engagement": 0.7,
                "stability": 0.7, "composed": 0.7, "interview": 0.75},
    "neutral": {"confidence": 0.6, "anxiety": 0.1, "engagement": 0.4,
                "stability": 0.8, "composed": 0.8, "interview": 0.60},
    "fear":    {"confidence": 0.2, "anxiety": 0.7, "engagement": 0.3,
                "stability": 0.3, "composed": 0.2, "interview": 0.25},
    "angry":   {"confidence": 0.3, "anxiety": 0.6, "engagement": 0.4,
                "stability": 0.3, "composed": 0.2, "interview": 0.30},
    "sad":     {"confidence": 0.3, "anxiety": 0.4, "engagement": 0.3,
                "stability": 0.4, "composed": 0.3, "interview": 0.30},
    "disgust": {"confidence": 0.3, "anxiety": 0.5, "engagement": 0.4,
                "stability": 0.3, "composed": 0.2, "interview": 0.25},
    "surprise":{"confidence": 0.5, "anxiety": 0.4, "engagement": 0.8,
                "stability": 0.4, "composed": 0.4, "interview": 0.50},
    "calm":    {"confidence": 0.7, "anxiety": 0.1, "engagement": 0.5,
                "stability": 0.9, "composed": 0.9, "interview": 0.75},
}

INTENSITY_SCALE: Dict[str, float] = {
    "LO": 0.7,
    "MD": 1.0,
    "HI": 1.3,
    "XX": 1.0,
    "01": 1.0,
    "02": 1.3,
}

# Emotion polarity groupings used by TREND_RULES
POSITIVE_EMOTIONS: frozenset = frozenset({"happy", "calm", "surprise"})
NEGATIVE_EMOTIONS: frozenset = frozenset({"fear", "angry", "sad", "disgust"})
NEUTRAL_EMOTIONS:  frozenset = frozenset({"neutral"})

# High-intensity codes that can produce non-flat trend labels
_HIGH_INTENSITY_CODES: frozenset = frozenset({"HI", "02"})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_behavioral_scores(emotion: str, intensity: str) -> Dict[str, float]:
    """
    Apply intensity scaling to base emotion scores and clamp results to [0.0, 1.0].

    Args:
        emotion:   One of the 8 emotion names present in EMOTION_MAP.
        intensity: One of the 6 keys present in INTENSITY_SCALE
                   (LO, MD, HI, XX, 01, 02).

    Returns:
        Dict mapping each of the 6 trait names to a float in [0.0, 1.0].

    Raises:
        KeyError: If ``emotion`` or ``intensity`` is not a recognised key.
    """
    if emotion not in EMOTION_MAP:
        raise KeyError(
            f"Unknown emotion: '{emotion}'. "
            f"Valid options: {sorted(EMOTION_MAP.keys())}"
        )
    if intensity not in INTENSITY_SCALE:
        raise KeyError(
            f"Unknown intensity: '{intensity}'. "
            f"Valid options: {sorted(INTENSITY_SCALE.keys())}"
        )

    scale = INTENSITY_SCALE[intensity]
    return {
        trait: min(1.0, max(0.0, base_val * scale))
        for trait, base_val in EMOTION_MAP[emotion].items()
    }


def get_trend_label(emotion: str, intensity: str) -> int:
    """
    Derive the engagement-trend label from emotion polarity and intensity.

    Resolution priority (mirrors CLAUDE.md TREND_RULES):
      1. Neutral emotion → always flat (1), regardless of intensity.
      2. Low or medium intensity (LO, MD, XX, 01) → flat (1).
      3. High intensity (HI, 02) with positive emotion → rising (0).
      4. High intensity (HI, 02) with negative emotion → declining (2).

    Args:
        emotion:   One of the 8 emotion names.
        intensity: One of the 6 intensity codes.

    Returns:
        Integer label: 0 = rising, 1 = flat, 2 = declining.

    Raises:
        KeyError: If ``emotion`` or ``intensity`` is not recognised.
    """
    if emotion not in EMOTION_MAP:
        raise KeyError(f"Unknown emotion: '{emotion}'")
    if intensity not in INTENSITY_SCALE:
        raise KeyError(f"Unknown intensity: '{intensity}'")

    # Rule 1 — neutral is always flat
    if emotion in NEUTRAL_EMOTIONS:
        return 1

    # Rules 2a/2b — low or medium intensity is flat for all polarities
    if intensity not in _HIGH_INTENSITY_CODES:
        return 1

    # Rule 3 / Rule 4 — high intensity, polarity decides
    if emotion in POSITIVE_EMOTIONS:
        return 0  # rising
    if emotion in NEGATIVE_EMOTIONS:
        return 2  # declining

    # Defensive fallback — should be unreachable with valid inputs
    return 1
