# EraMatch Behavioral AI — Orchestrator (CLAUDE.md)

> This file is read FIRST by every agent on every sub-task.
> It is the single source of truth for constraints, schemas, and trial definitions.

---

## Non-Negotiable Constraint

The behavioral analysis — predicting confidence_level, anxiety_signal, engagement_level,
emotional_stability, dominant_emotion, engagement_trend, composed_ratio, behavioral_summary
— must be produced by custom-trained PyTorch neural networks only.

### FORBIDDEN for the main behavioral task
- DeepFace, FER library, py-feat, OpenFace, face_recognition
- Any HuggingFace pipeline() or AutoModel call for emotion or face analysis
- AWS Rekognition, Google Vision, Azure Face API, or any cloud vision API
- Any sklearn classifier applied directly to produce behavioral outputs
- Any pretrained torchvision model used as the primary feature extractor

### ALLOWED as preprocessing or assist tools only
- OpenCV — frame extraction, resizing, face detection as preprocessing
- numpy / torch — tensor math and array operations
- ffmpeg — video format conversion (FLV → MP4)
- Optuna — hyperparameter search
- torchvision.transforms — data augmentation (NOT models)
- Python logging, pathlib, json — standard utilities

---

## Two Trials

Both trials must be built entirely in PyTorch from random weight initialisation.
No pretrained weights of any kind may be loaded.

> **Trial C exemption (user-authorized, June 2026):** trial_c/ uses an
> ImageNet-pretrained ResNet-18 backbone (transfer learning). This was
> explicitly approved by the project owner after trials A and B hit the
> from-scratch performance ceiling (regression collapse to label mean on
> CREMA-D). The no-pretrained rule still applies to trials A and B.

### Trial A — Custom Depthwise Separable CNN + Transformer
**Justified by:** Howard et al. (2017) MobileNets arXiv:1704.04861;
Shi et al. (2022) DSA-CNN on RAF-DB doi:10.1117/1.JEI.31.4.043056;
Xiong et al. (2020) Pre-LN Transformer ICML 2020.

- NB-A1 (trial_a/model_nba.py): 4-stage depthwise separable CNN → 6 behavioral floats
- NB-B1 (trial_a/model_nbb.py): frozen NB-A1 backbone + 2-layer Pre-LN Transformer
  → 5 behavioral floats + 3-class trend head

### Trial B — Custom Patch ViT + Bidirectional LSTM
**Justified by:** Dosovitskiy et al. (2020) ViT arXiv:2010.11929;
Fan et al. (2022) FER-PCVT doi:10.3390/brainsci12121626;
Schuster & Paliwal (1997) Bidirectional RNNs IEEE Trans. Signal Processing.

- NB-A2 (trial_b/model_nba.py): patch embedder (16×16 patches, CLS token) → 6 behavioral floats
- NB-B2 (trial_b/model_nbb.py): frozen NB-A2 embedder + Bi-LSTM (2 layers, hidden=128)
  → 5 behavioral floats + 3-class trend head

---

## Datasets

| Dataset | Role | Citation |
|---------|------|---------|
| RAF-DB (Kaggle: shuvoalok/raf-db-dataset) | Training — single-frame models | Li & Deng, CVPR 2017 |
| FER2013 (Kaggle: msambare/fer2013) | Generalization test ONLY — never train | Goodfellow et al., 2013 |
| CREMA-D (Kaggle: stefanogiannini/crema-d-video) | Training — temporal models | Cao et al., IEEE TAFFC 2014 |
| RAVDESS (Kaggle: adrivg/ravdess-emotional-speech-video) | Training — temporal models (optional) | Livingstone & Russo, PLoS ONE 2018 |

---

## Heuristic Label Mapping

Justified by: Kim & Jo (2020) A-Situ Scientific Reports; Ekman (1992) basic emotions.
No dataset provides ground-truth behavioral scores; proxy labels are derived from emotion
categories using psychology-informed rules — a documented approach in affective computing.

```python
EMOTION_MAP = {
    "happy":    {"confidence":0.8, "anxiety":0.1, "engagement":0.7,
                 "stability":0.7, "composed":0.7, "interview":0.75},
    "neutral":  {"confidence":0.6, "anxiety":0.1, "engagement":0.4,
                 "stability":0.8, "composed":0.8, "interview":0.60},
    "fear":     {"confidence":0.2, "anxiety":0.7, "engagement":0.3,
                 "stability":0.3, "composed":0.2, "interview":0.25},
    "angry":    {"confidence":0.3, "anxiety":0.6, "engagement":0.4,
                 "stability":0.3, "composed":0.2, "interview":0.30},
    "sad":      {"confidence":0.3, "anxiety":0.4, "engagement":0.3,
                 "stability":0.4, "composed":0.3, "interview":0.30},
    "disgust":  {"confidence":0.3, "anxiety":0.5, "engagement":0.4,
                 "stability":0.3, "composed":0.2, "interview":0.25},
    "surprise": {"confidence":0.5, "anxiety":0.4, "engagement":0.8,
                 "stability":0.4, "composed":0.4, "interview":0.50},
    "calm":     {"confidence":0.7, "anxiety":0.1, "engagement":0.5,
                 "stability":0.9, "composed":0.9, "interview":0.75},
}

INTENSITY_SCALE = {"LO":0.7, "MD":1.0, "HI":1.3, "XX":1.0,
                   "01":1.0, "02":1.3}

# After applying intensity: clamp ALL values to [0.0, 1.0]

TREND_RULES = {
    # (emotion_polarity, intensity) → label
    # high positive + high intensity → rising
    # neutral or low intensity      → flat
    # high negative + high intensity → declining
    ("positive", "HI"): 0,  # rising
    ("positive", "02"): 0,
    ("neutral",  "any"): 1, # flat
    ("any",      "LO"): 1,
    ("any",      "MD"): 1,
    ("negative", "HI"): 2,  # declining
    ("negative", "02"): 2,
}
# positive emotions: happy, calm, surprise
# negative emotions: fear, angry, sad, disgust
# neutral: neutral
```

---

## Required Output Schema

Both trials must produce this exact JSON structure. Field names are case-sensitive.

```json
{
  "confidence_level":   0.0,
  "anxiety_signal":     0.0,
  "engagement_level":   0.0,
  "emotional_stability":0.0,
  "dominant_emotion":   "calm",
  "engagement_trend":   "rising",
  "composed_ratio":     0.0,
  "behavioral_summary": "One to two sentence plain English description."
}
```

- dominant_emotion: string, one of the 8 emotion names, never an integer
- engagement_trend: exactly "rising", "flat", or "declining"
- composed_ratio: fraction of frames in a neutral/calm state (computed from frame-level predictions)
- behavioral_summary: generated by the FastAPI layer from the numeric scores, not by a pretrained LLM

---

## Actor-Aware Splitting (Mandatory)

Justified by: Gómez-Zaragozá et al. (2024) EMOVOME arXiv:2403.02167;
subject-independent evaluation prevents identity leakage.

Split rule: 80% of unique actor IDs → train; 10% → validation; 10% → test.
A single actor ID must NEVER appear in more than one split.
Random clip-level splits are FORBIDDEN.

CREMA-D actor ID: first 4 digits of filename (e.g. 1001_IEO_ANG_HI → actor 1001)
RAVDESS actor ID: last 2 digits of filename (e.g. 02-01-06-01-02-01-12 → actor 12)

---

## Agent Roles

| Agent | File | Responsibility |
|-------|------|----------------|
| Builder | agents/builder.md | Write code, train models, save outputs |
| Reviewer | agents/reviewer.md | Read code, detect all error types, write fix list |
| Tester | agents/tester.md | Run code, catch runtime bugs, report failures |

Iteration cycle:
Builder writes → Reviewer audits → Builder fixes → Tester runs →
Builder fixes runtime bugs → repeat until Tester passes all tests.
Maximum 3 cycles per sub-task before escalating to human review.

---

## Code Quality Standards

- Module-level docstrings on every file
- Docstrings on every class and public function
- Type hints on all public function signatures
- Specific exceptions only — no bare `except:` clauses
- Use `pathlib.Path` for all file paths — no hardcoded absolute paths
- Training logs: use Python `logging` module with timestamps
- Every training run must log: epoch, train_loss, val_MAE (per trait), val_trend_accuracy
- Save results to outputs/trial_[a|b]_results.json after each completed training

---

## FastAPI Microservice

- Port: 8001
- Endpoint: POST /analyze
- Input: {"video_url": "https://..."}
- Output: behavioral_tags JSON (schema above)
- Uses the best-performing trial checkpoint
- behavioral_summary is generated programmatically from numeric scores — no LLM call

---

## Execution Phases

Phase 1 — Shared infrastructure:
  Builder → shared/heuristic_map.py, dataset_loader.py, metrics.py
  Reviewer → audit Phase 1
  Tester → test_heuristics.py, test_data_loaders.py

Phase 2 — Trial A (NB-A1 then NB-B1):
  Builder → write → Reviewer → audit → Builder → fix → Tester → run → loop

Phase 3 — Trial B (NB-A2 then NB-B2):
  Same structure as Phase 2

Phase 4 — Service and comparison:
  Builder → fastapi_service/main.py
  Tester → test_api_endpoint.py
  Builder → outputs/comparison_report.md
