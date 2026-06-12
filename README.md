# EraMatch Behavioral AI

Behavioral analysis of interview videos from facial expressions. A FastAPI
microservice receives a video URL and returns eight behavioral indicators
(confidence, anxiety, engagement, stability, dominant emotion, engagement
trend, composed ratio, and a plain-English summary) for the recruiter
dashboard.

Three model approaches are implemented and compared; the service automatically
deploys the best one that passes a built-in collapse check.

| | Trial A | Trial B | **Trial C (deployed)** |
|---|---|---|---|
| Frame model | Depthwise-separable CNN (scratch) | Patch ViT (scratch) | **ResNet-18 (ImageNet transfer)** |
| Temporal model | Pre-LN Transformer | Bi-LSTM | Pre-LN Transformer |
| Frame-model val MAE | 0.142 | 0.158 | **0.088** |
| Emotion accuracy (7-class) | 40 % | 35 % | **78 %** |
| Temporal val MAE (baseline 0.180) | 0.175 | 0.175 | **0.119** |

Full details, integration guide, and per-trait results:
[`outputs/EraMatch_Behavioral_AI_Report.md`](outputs/EraMatch_Behavioral_AI_Report.md)

---

## Quick Start

### 1. Environment

```bash
# Python 3.11; uv recommended
uv venv
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # or CPU wheels
uv pip install fastapi uvicorn pydantic opencv-python numpy pandas optuna pytest pillow
```

`ffmpeg` must be on PATH if you train on CREMA-D (FLV → MP4 conversion).

### 2. Datasets (download from Kaggle, place under `data/`)

| Dataset | Kaggle slug | Expected path | Role |
|---|---|---|---|
| RAF-DB | `shuvoalok/raf-db-dataset` | `data/raf-db/DATASET/{train,test}/1..7/` | train single-frame models |
| CREMA-D | `stefanogiannini/crema-d-video` | `data/crema-d/*.flv` | train temporal models |
| FER2013 | `msambare/fer2013` | `data/fer2013/{train,test}/<emotion>/` | generalization test only |

### 3. Train

```bash
python train_all.py          # all six models in order, skips existing checkpoints
# or individually:
python trial_c/train_nba.py              # frame model (transfer learning)
python trial_c/train_nbb.py              # temporal model (auto re-extracts features)
python eval_fer2013.py                   # out-of-distribution evaluation, all trials
```

Checkpoints and results JSONs land in `outputs/`. On a GTX 1650 (4 GB), Trial C
trains end-to-end in roughly 70 minutes; Trials A and B take longer and exist
for comparison.

### 4. Serve

```bash
python fastapi_service/main.py           # http://0.0.0.0:8001
```

```bash
curl -X POST http://localhost:8001/analyze \
  -H "Content-Type: application/json" \
  -d '{"video_url": "https://example.com/interview.mp4"}'
```

Response:

```json
{
  "confidence_level": 0.34,
  "anxiety_signal": 0.44,
  "engagement_level": 0.39,
  "emotional_stability": 0.40,
  "dominant_emotion": "sad",
  "engagement_trend": "flat",
  "composed_ratio": 0.07,
  "behavioral_summary": "The candidate displays low confidence with some anxiety signals and low engagement throughout the clip. Engagement trend is flat over the course of the recording."
}
```

### 5. Analyze a local video (no HTTP)

```bash
python analyze_local.py interview.mp4 [--chunk-sec 15] [--frames 8]
```

Prints a per-15-second segment table plus a video-level engagement trend —
recommended over the single-call endpoint for videos longer than ~30 seconds.

### 6. Test

```bash
python -m pytest tests/ -q
```

---

## Repository Layout

```
shared/            heuristic label mapping, dataset loaders, metrics, face crop
trial_a/           scratch CNN + transformer temporal model
trial_b/           scratch patch-ViT + Bi-LSTM temporal model
trial_c/           ResNet-18 transfer learning + transformer temporal model (deployed)
fastapi_service/   POST /analyze microservice with sensitivity-gated model selection
tests/             unit, shape, API, and regression test suites
outputs/           checkpoints, results JSONs, feature report
analyze_local.py   segment-level analysis of a local video file
eval_fer2013.py    out-of-distribution evaluation for all frame models
train_all.py       sequential training pipeline for all six models
probe_collapse.py  diagnostic: does the deployed model respond to its input?
probe_features.py  diagnostic: linear-probe signal check on cached features
```

## How It Works

1. **Labels.** No dataset provides ground-truth behavioral scores, so emotion
   labels (happy, sad, fear, …) are mapped to six behavioral scores with a
   psychology-informed lookup table, scaled by the clip's emotion intensity.
2. **Frame model (NB-A).** Predicts the six scores per frame and, through an
   auxiliary class-weighted head, the emotion class itself. At inference the
   emotion softmax is prior-corrected (divided by the training class weights)
   before deriving `dominant_emotion` and `composed_ratio`.
3. **Temporal model (NB-B).** A sequence model over 8 frame features predicts
   the five video-level scores and the engagement-trend class. Trained with
   class-weighted trend loss (94 % of trend labels are "flat" by construction).
4. **Actor-aware splits.** Train/val/test partitions never share an actor, so
   models cannot score by recognizing identities.
5. **Sensitivity-gated deployment.** At startup the service rejects any
   candidate model whose outputs for a flat-gray clip and a random-noise clip
   are nearly identical (a collapsed constant predictor) — validation MAE alone
   cannot catch this failure mode on mean-dominated labels.

## Honest Limitations

- Scores are **heuristic proxies** derived from acted-emotion datasets, not
  validated behavioral measurements. Treat them as one weak, indicative signal.
- The audio track is unused (visual-only analysis).
- Short clips almost always yield a "flat" engagement trend; use the
  segment-level analyzer for long videos.
- Automated interview assessment is regulated in several jurisdictions
  (EU AI Act, NYC AEDT law) — obtain legal review before production use.
