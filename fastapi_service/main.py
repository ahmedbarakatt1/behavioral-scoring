"""
FastAPI microservice — EraMatch Behavioral AI.

Endpoint: POST /analyze
Port: 8001

Input:  {"video_url": "https://..."}
Output: 8-field behavioral JSON (confidence_level, anxiety_signal,
        engagement_level, emotional_stability, dominant_emotion,
        engagement_trend, composed_ratio, behavioral_summary)

Model selection: loads the NB-B trial (A or B) whose best_val_mae is lower
according to outputs/trial_[a|b]_nbb_results.json. Falls back to trial A
with random weights if no checkpoints are found (useful for API-shape tests).

behavioral_summary is generated programmatically from score thresholds.
No pretrained weights, HuggingFace pipelines, or cloud vision APIs are used.
"""

import json
import logging
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Project-root-relative paths (robust regardless of CWD)
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from shared.dataset_loader import EMOTION_CLASSES
from shared.face_crop import detect_and_crop_face as _detect_and_crop_face
from shared.heuristic_map import EMOTION_MAP
from trial_a.model_nba import TrialACNN
from trial_a.model_nbb import TrialATemporalModel
from trial_b.model_nba import TrialBViT
from trial_b.model_nbb import TrialBTemporalModel
from trial_c.model_nbb import TrialCTemporalModel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUTPUTS_DIR:        Path  = _PROJECT_ROOT / "outputs"
NUM_FRAMES:         int   = 8
TREND_LABELS:       Dict  = {0: "rising", 1: "flat", 2: "declining"}
COMPOSED_EMOTIONS:  frozenset = frozenset({"neutral", "calm"})

# Trait order must match training labels (TRAITS_6 in train_nba.py)
_TRAITS_6: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed", "interview"
]
_EMOTIONS_LIST: List[str] = list(EMOTION_MAP.keys())

# Pre-build emotion base-score matrix for nearest-neighbor lookup
_EMOTION_BASE: np.ndarray = np.array(
    [[EMOTION_MAP[e][t] for t in _TRAITS_6] for e in _EMOTIONS_LIST],
    dtype=np.float32,
)  # shape (8, 6)

_FRAME_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
])

# Face cropping lives in shared.face_crop so the training data pipeline and
# the inference path apply the identical preprocessing (imported above).

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fastapi_service")


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    """POST /analyze request body."""
    video_url: str


class BehavioralResponse(BaseModel):
    """POST /analyze response — matches CLAUDE.md required output schema."""
    confidence_level:    float
    anxiety_signal:      float
    engagement_level:    float
    emotional_stability: float
    dominant_emotion:    str
    engagement_trend:    str
    composed_ratio:      float
    behavioral_summary:  str


# ---------------------------------------------------------------------------
# Model selection and loading
# ---------------------------------------------------------------------------

# A model whose regression output to dense random texture is indistinguishable
# from its output to a flat gray field is not reading spatial structure — it
# has collapsed to a constant predictor. Val MAE alone cannot detect this:
# on mean-dominated heuristic labels a collapsed model scores near-baseline
# MAE, occasionally edging out a genuinely input-sensitive one.
_SENSITIVITY_THRESHOLD: float = 0.02


def _candidate_trials() -> List[Tuple[str, float, Optional[Path], Optional[Path]]]:
    """
    List available trials ordered by NB-B best_val_mae (ascending).

    Returns:
        List of (trial, mae, nba_ckpt, nbb_ckpt); checkpoint paths are None
        when the file does not exist.
    """
    candidates = []
    for trial in ("a", "b", "c"):
        results = OUTPUTS_DIR / f"trial_{trial}_nbb_results.json"
        mae = float("inf")
        if results.exists():
            mae = json.loads(results.read_text()).get("best_val_mae", float("inf"))
        nba_ckpt = OUTPUTS_DIR / f"trial_{trial}_nba_best.pth"
        nbb_ckpt = OUTPUTS_DIR / f"trial_{trial}_nbb_best.pth"
        candidates.append((
            trial, mae,
            nba_ckpt if nba_ckpt.exists() else None,
            nbb_ckpt if nbb_ckpt.exists() else None,
        ))
    candidates.sort(key=lambda c: c[1])
    return candidates


def _output_sensitivity(nbb_model: torch.nn.Module, device: torch.device) -> float:
    """
    Measure input sensitivity of the NB-B regression head.

    Feeds a constant-gray clip and a seeded random-noise clip through the
    model and returns the L2 distance between the two 5-dim regression
    outputs. A collapsed (constant-predictor) model returns ~0.

    Args:
        nbb_model: NB-B temporal model in eval mode on ``device``.
        device:    Compute device.

    Returns:
        L2 distance between the gray-input and noise-input regression vectors.
    """
    gray  = torch.full((1, NUM_FRAMES, 3, 224, 224), 0.5, device=device)
    noise = torch.from_numpy(
        np.random.default_rng(0).random((1, NUM_FRAMES, 3, 224, 224), dtype=np.float32)
    ).to(device)
    with torch.no_grad():
        reg_gray, _  = nbb_model(gray)
        reg_noise, _ = nbb_model(noise)
    return float(torch.linalg.vector_norm(reg_gray - reg_noise))


def _load_models(
    trial: str,
    nbb_ckpt: Optional[Path],
    device: torch.device,
) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """
    Instantiate and optionally load checkpoint weights for NB-B and its backbone.

    Returns (nba_model, nbb_model) both in eval mode on device.
    The nba_model is the backbone embedded inside nbb_model — no separate
    checkpoint is needed because the full NB-B state dict includes it.
    """
    if trial == "a":
        nbb_model: torch.nn.Module = TrialATemporalModel()
    elif trial == "b":
        nbb_model = TrialBTemporalModel()
    else:
        nbb_model = TrialCTemporalModel()

    if nbb_ckpt is not None:
        nbb_model.load_state_dict(torch.load(nbb_ckpt, map_location=device))
        logger.info("Loaded NB-B checkpoint: %s", nbb_ckpt)
    else:
        logger.warning("No NB-B checkpoint found — using random weights (API shape tests only)")

    nbb_model.to(device).eval()
    # Backbone is embedded inside nbb_model; already on device after .to(device)
    nba_model = nbb_model.backbone
    nba_model.eval()
    return nba_model, nbb_model


# ---------------------------------------------------------------------------
# Module-level model instantiation (runs at import / startup)
# ---------------------------------------------------------------------------

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Inference device: %s", _device)

# Walk candidates in val-MAE order; deploy the first that passes the
# input-sensitivity check. Fall back to the lowest-MAE trial if none pass.
_selected_trial: str = "a"
_nba_ckpt_path: Optional[Path] = None
_nbb_ckpt_path: Optional[Path] = None
_nba_model: torch.nn.Module
_nbb_model: torch.nn.Module

_loaded = None
for _trial, _mae, _nba_ckpt, _nbb_ckpt in _candidate_trials():
    _models = _load_models(_trial, _nbb_ckpt, _device)
    if _loaded is None:   # remember the lowest-MAE trial as fallback
        _loaded = (_trial, _nba_ckpt, _nbb_ckpt, _models)
    _sens = _output_sensitivity(_models[1], _device)
    if _sens >= _SENSITIVITY_THRESHOLD:
        logger.info(
            "Selected trial: %s (val_MAE=%.5f, sensitivity=%.4f) | NB-B ckpt: %s",
            _trial, _mae, _sens, _nbb_ckpt,
        )
        _loaded = (_trial, _nba_ckpt, _nbb_ckpt, _models)
        break
    logger.warning(
        "Trial %s rejected: output sensitivity %.4f < %.2f (collapsed model) "
        "despite val_MAE=%.5f", _trial, _sens, _SENSITIVITY_THRESHOLD, _mae,
    )
else:
    logger.warning("No trial passed the sensitivity check — using lowest-MAE trial")

_selected_trial, _nba_ckpt_path, _nbb_ckpt_path, (_nba_model, _nbb_model) = _loaded


def _load_emotion_prior_correction(trial: str) -> Optional[torch.Tensor]:
    """
    Load the emotion-head training class weights for prior correction.

    The emotion head is trained with class-weighted CrossEntropyLoss, which
    tilts uncertain predictions toward rare classes (e.g. fear).  Dividing the
    softmax output by the training weights recovers the unbiased posterior.

    Args:
        trial: "a" or "b".

    Returns:
        Tensor of shape (7,) on the inference device, or None when the
        results JSON does not record the weights.
    """
    results_json = OUTPUTS_DIR / f"trial_{trial}_nba_results.json"
    if not results_json.exists():
        return None
    weights = json.loads(results_json.read_text()).get("emotion_class_weights")
    if not weights:
        return None
    return torch.tensor(weights, dtype=torch.float32, device=_device)


_emotion_prior_weights = _load_emotion_prior_correction(_selected_trial)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="EraMatch Behavioral AI",
    description="Custom-trained behavioral analysis from video clips.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Video download and frame extraction
# ---------------------------------------------------------------------------

def download_and_extract_frames(url: str) -> np.ndarray:
    """
    Download a video from url and extract NUM_FRAMES uniform frames.

    Args:
        url: HTTP(S) URL pointing to a video file.

    Returns:
        Float32 array of shape (NUM_FRAMES, 3, 224, 224) with values in [0, 1].

    Raises:
        HTTPException 400: If the download fails.
        HTTPException 422: If the video cannot be decoded.
    """
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "EraMatch/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            video_bytes = resp.read()
    except urllib.error.URLError as exc:
        raise HTTPException(status_code=400, detail=f"Video download failed: {exc}")

    suffix = Path(url.split("?")[0]).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    try:
        return _extract_frames_from_path(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)


def _extract_frames_from_path(video_path: str) -> np.ndarray:
    """
    Uniformly sample NUM_FRAMES frames from a local video file.

    Args:
        video_path: Filesystem path to the video file.

    Returns:
        Float32 array of shape (NUM_FRAMES, 3, 224, 224) with values in [0, 1].

    Raises:
        HTTPException 422: If the file cannot be opened or has no frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise HTTPException(status_code=422, detail=f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        raise HTTPException(status_code=422, detail="Video has no readable frames")

    indices = np.linspace(0, max(total - 1, 0), NUM_FRAMES, dtype=int)
    frames: List[np.ndarray] = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)  # black fallback
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = _detect_and_crop_face(frame_rgb)   # crop to face region
        tensor = _FRAME_TRANSFORM(frame_rgb)            # resize → (3,224,224) in [0,1]
        frames.append(tensor.numpy())

    cap.release()
    return np.stack(frames, axis=0).astype(np.float32)   # (8, 3, 224, 224)


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _nearest_emotion(scores_6: np.ndarray) -> str:
    """
    Map 6-dim behavioral scores to the closest emotion name by L2 distance.

    Args:
        scores_6: Array of shape (6,) corresponding to _TRAITS_6.

    Returns:
        Emotion name string (one of the 8 EMOTION_MAP keys).
    """
    dists = np.linalg.norm(_EMOTION_BASE - scores_6[None, :], axis=1)
    return _EMOTIONS_LIST[int(np.argmin(dists))]


def _generate_summary(
    confidence: float,
    anxiety: float,
    engagement: float,
    trend: str,
) -> str:
    """
    Generate a two-sentence plain-English behavioral summary from numeric scores.

    Args:
        confidence: Predicted confidence_level in [0, 1].
        anxiety:    Predicted anxiety_signal in [0, 1].
        engagement: Predicted engagement_level in [0, 1].
        trend:      Engagement trend string ("rising", "flat", or "declining").

    Returns:
        Non-empty string of at least two sentences.
    """
    if confidence >= 0.70:
        conf_desc = "high confidence"
    elif confidence >= 0.45:
        conf_desc = "moderate confidence"
    else:
        conf_desc = "low confidence"

    if anxiety < 0.30:
        anx_desc = "minimal visible anxiety"
    elif anxiety < 0.55:
        anx_desc = "some anxiety signals"
    else:
        anx_desc = "elevated anxiety"

    if engagement >= 0.65:
        eng_desc = "strong engagement"
    elif engagement >= 0.40:
        eng_desc = "moderate engagement"
    else:
        eng_desc = "low engagement"

    sentence1 = (
        f"The candidate displays {conf_desc} with {anx_desc} "
        f"and {eng_desc} throughout the clip."
    )
    sentence2 = f"Engagement trend is {trend} over the course of the recording."
    return f"{sentence1} {sentence2}"


def _run_inference(frames_np: np.ndarray) -> Dict:
    """
    Run NB-A (per-frame) and NB-B (temporal) inference on 8 extracted frames.

    Args:
        frames_np: Float32 array of shape (8, 3, 224, 224) with values in [0, 1].

    Returns:
        Dict with all 7 non-summary output fields.
    """
    frames_tensor = torch.from_numpy(frames_np).to(_device)   # (8, 3, 224, 224)

    with torch.no_grad():
        # Per-frame NB-A predictions → dominant_emotion + composed_ratio.
        # Trial A's backbone has a trained 7-class emotion head — use it
        # directly; otherwise fall back to nearest-EMOTION_MAP lookup on the
        # 6-dim behavioural scores.
        if hasattr(_nba_model, "forward_with_emotion"):
            nba_out, emotion_logits = _nba_model.forward_with_emotion(frames_tensor)
            emotion_probs = torch.softmax(emotion_logits, dim=1)
            if _emotion_prior_weights is not None:
                # Undo the weighted-CE training bias toward rare classes
                emotion_probs = emotion_probs / _emotion_prior_weights
            frame_emotions = [
                EMOTION_CLASSES[int(i)]
                for i in emotion_probs.argmax(dim=1).cpu().tolist()
            ]
        else:
            nba_out = _nba_model(frames_tensor)            # (8, 6)
            nba_np  = nba_out.cpu().numpy()
            frame_emotions = [_nearest_emotion(nba_np[i]) for i in range(NUM_FRAMES)]

        # Temporal NB-B prediction → 5 aggregate scores + trend
        video_tensor              = frames_tensor.unsqueeze(0)   # (1, 8, 3, 224, 224)
        reg_out, trend_logits     = _nbb_model(video_tensor)
        reg_np                    = reg_out.cpu().numpy()[0]     # (5,)
        trend_idx                 = int(trend_logits.argmax(dim=1).cpu().item())

    dominant_emotion = Counter(frame_emotions).most_common(1)[0][0]

    # Composed ratio: fraction of frames whose closest emotion is neutral or calm
    composed_ratio = sum(1 for e in frame_emotions if e in COMPOSED_EMOTIONS) / NUM_FRAMES

    return {
        "confidence_level":    float(np.clip(reg_np[0], 0.0, 1.0)),
        "anxiety_signal":      float(np.clip(reg_np[1], 0.0, 1.0)),
        "engagement_level":    float(np.clip(reg_np[2], 0.0, 1.0)),
        "emotional_stability": float(np.clip(reg_np[3], 0.0, 1.0)),
        "dominant_emotion":    dominant_emotion,
        "engagement_trend":    TREND_LABELS[trend_idx],
        "composed_ratio":      float(composed_ratio),
    }


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post("/analyze", response_model=BehavioralResponse)
def analyze(request: AnalyzeRequest) -> BehavioralResponse:
    """
    Analyze behavioral patterns in a video clip.

    Downloads the video from video_url, extracts 8 uniform frames, runs
    custom-trained PyTorch models (no cloud APIs), and returns 8 behavioral
    scores including a programmatically generated plain-English summary.
    """
    logger.info("Analyzing video URL: %s", request.video_url)

    try:
        frames_np = download_and_extract_frames(request.video_url)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error during video download/extraction")
        raise HTTPException(status_code=422, detail=f"Video processing failed: {exc}") from exc

    try:
        raw = _run_inference(frames_np)
    except Exception as exc:
        logger.exception("Model inference failed")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    summary = _generate_summary(
        confidence=raw["confidence_level"],
        anxiety=raw["anxiety_signal"],
        engagement=raw["engagement_level"],
        trend=raw["engagement_trend"],
    )

    return BehavioralResponse(
        confidence_level=raw["confidence_level"],
        anxiety_signal=raw["anxiety_signal"],
        engagement_level=raw["engagement_level"],
        emotional_stability=raw["emotional_stability"],
        dominant_emotion=raw["dominant_emotion"],
        engagement_trend=raw["engagement_trend"],
        composed_ratio=raw["composed_ratio"],
        behavioral_summary=summary,
    )


# ---------------------------------------------------------------------------
# Entry point (run with: python fastapi_service/main.py from project root)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_service.main:app", host="0.0.0.0", port=8001, reload=False)
