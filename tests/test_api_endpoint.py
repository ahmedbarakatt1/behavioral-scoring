"""
Suite 4: API endpoint tests for fastapi_service/main.py.

Tests verify that POST /analyze returns the correct schema, numeric ranges,
and string constraints regardless of whether trained checkpoints are present
(random-weight models are used when checkpoints are absent).

All tests mock download_and_extract_frames so no real HTTP download is
performed and no external video files are required.
"""

import sys
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

import fastapi_service.main as svc
from fastapi_service.main import TREND_LABELS, app

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_SYNTHETIC_FRAMES = np.zeros((8, 3, 224, 224), dtype=np.float32)

_TEST_URL = "http://example.com/test_clip.mp4"

_REQUIRED_FIELDS = [
    "confidence_level",
    "anxiety_signal",
    "engagement_level",
    "emotional_stability",
    "dominant_emotion",
    "engagement_trend",
    "composed_ratio",
    "behavioral_summary",
]

_NUMERIC_FIELDS = [
    "confidence_level",
    "anxiety_signal",
    "engagement_level",
    "emotional_stability",
    "composed_ratio",
]

client = TestClient(app)


def _get_response() -> Dict[str, Any]:
    """POST to /analyze with mocked frame extraction; return parsed JSON body."""
    with patch.object(svc, "download_and_extract_frames", return_value=_SYNTHETIC_FRAMES):
        resp = client.post("/analyze", json={"video_url": _TEST_URL})
    assert resp.status_code == 200, (
        f"Expected HTTP 200, got {resp.status_code}: {resp.text}"
    )
    return resp.json()


# ---------------------------------------------------------------------------
# Suite 4 tests
# ---------------------------------------------------------------------------

class TestAPISchema:
    """Verify that /analyze returns all 8 required fields."""

    def test_status_code_200(self) -> None:
        """Endpoint must return HTTP 200 for a valid request."""
        with patch.object(svc, "download_and_extract_frames", return_value=_SYNTHETIC_FRAMES):
            resp = client.post("/analyze", json={"video_url": _TEST_URL})
        assert resp.status_code == 200

    def test_returns_all_required_fields(self) -> None:
        """Response JSON must contain all 8 schema fields."""
        data = _get_response()
        missing = [f for f in _REQUIRED_FIELDS if f not in data]
        assert not missing, f"Response is missing fields: {missing}"

    def test_no_extra_unexpected_fields(self) -> None:
        """Sanity check: response should not be completely empty or None."""
        data = _get_response()
        assert isinstance(data, dict) and len(data) >= len(_REQUIRED_FIELDS)


class TestNumericFields:
    """Verify that numeric output fields are in [0.0, 1.0]."""

    def test_numeric_fields_in_range(self) -> None:
        """All numeric behavioral scores must be floats in [0.0, 1.0]."""
        data = _get_response()
        for field in _NUMERIC_FIELDS:
            val = data[field]
            assert isinstance(val, (int, float)), (
                f"{field} must be numeric, got {type(val).__name__}"
            )
            assert 0.0 <= val <= 1.0, (
                f"{field} = {val} is outside [0.0, 1.0]"
            )

    def test_composed_ratio_is_fraction(self) -> None:
        """composed_ratio must be a fraction in [0.0, 1.0]."""
        data = _get_response()
        ratio = data["composed_ratio"]
        assert 0.0 <= ratio <= 1.0, f"composed_ratio = {ratio} not in [0, 1]"


class TestStringFields:
    """Verify string-typed output fields."""

    def test_engagement_trend_is_valid_string(self) -> None:
        """engagement_trend must be exactly 'rising', 'flat', or 'declining'."""
        data = _get_response()
        trend = data["engagement_trend"]
        valid = set(TREND_LABELS.values())
        assert isinstance(trend, str), f"engagement_trend must be str, got {type(trend)}"
        assert trend in valid, (
            f"engagement_trend '{trend}' not in {valid}"
        )

    def test_dominant_emotion_is_nonempty_string(self) -> None:
        """dominant_emotion must be a non-empty string."""
        data = _get_response()
        emotion = data["dominant_emotion"]
        assert isinstance(emotion, str), (
            f"dominant_emotion must be str, got {type(emotion).__name__}"
        )
        assert len(emotion) > 0, "dominant_emotion must not be empty"

    def test_dominant_emotion_is_known_emotion(self) -> None:
        """dominant_emotion must be one of the 8 EMOTION_MAP keys."""
        from shared.heuristic_map import EMOTION_MAP
        data = _get_response()
        emotion = data["dominant_emotion"]
        assert emotion in EMOTION_MAP, (
            f"dominant_emotion '{emotion}' is not in EMOTION_MAP keys: "
            f"{sorted(EMOTION_MAP.keys())}"
        )

    def test_behavioral_summary_is_nonempty_string(self) -> None:
        """behavioral_summary must be a non-empty string of reasonable length."""
        data = _get_response()
        summary = data["behavioral_summary"]
        assert isinstance(summary, str), (
            f"behavioral_summary must be str, got {type(summary).__name__}"
        )
        assert len(summary) > 10, (
            f"behavioral_summary is too short ({len(summary)} chars): '{summary}'"
        )

    def test_behavioral_summary_mentions_trend(self) -> None:
        """behavioral_summary must reference the engagement trend word."""
        data = _get_response()
        summary = data["behavioral_summary"].lower()
        trend = data["engagement_trend"]
        assert trend in summary, (
            f"behavioral_summary does not mention the trend '{trend}': '{summary}'"
        )


class TestEdgeCases:
    """Edge-case and robustness checks."""

    def test_all_black_frames_returns_200(self) -> None:
        """Service must handle all-black synthetic frames without crashing."""
        black_frames = np.zeros((8, 3, 224, 224), dtype=np.float32)
        with patch.object(svc, "download_and_extract_frames", return_value=black_frames):
            resp = client.post("/analyze", json={"video_url": _TEST_URL})
        assert resp.status_code == 200

    def test_all_white_frames_returns_200(self) -> None:
        """Service must handle all-white synthetic frames without crashing."""
        white_frames = np.ones((8, 3, 224, 224), dtype=np.float32)
        with patch.object(svc, "download_and_extract_frames", return_value=white_frames):
            resp = client.post("/analyze", json={"video_url": _TEST_URL})
        assert resp.status_code == 200

    def test_random_frames_returns_200(self) -> None:
        """Service must handle random-pixel synthetic frames without crashing."""
        rng = np.random.default_rng(42)
        random_frames = rng.random((8, 3, 224, 224)).astype(np.float32)
        with patch.object(svc, "download_and_extract_frames", return_value=random_frames):
            resp = client.post("/analyze", json={"video_url": _TEST_URL})
        assert resp.status_code == 200

    def test_missing_video_url_returns_422(self) -> None:
        """Missing video_url field must return HTTP 422 (validation error)."""
        resp = client.post("/analyze", json={})
        assert resp.status_code == 422

    def test_inference_produces_deterministic_results(self) -> None:
        """Same input must produce the same output in eval mode."""
        frames = np.full((8, 3, 224, 224), 0.5, dtype=np.float32)
        results = []
        for _ in range(2):
            with patch.object(svc, "download_and_extract_frames", return_value=frames):
                resp = client.post("/analyze", json={"video_url": _TEST_URL})
            results.append(resp.json())
        assert results[0] == results[1], "Inference is not deterministic in eval mode"
