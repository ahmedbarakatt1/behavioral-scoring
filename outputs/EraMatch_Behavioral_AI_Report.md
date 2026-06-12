# EraMatch Behavioral AI — Feature Report

**Deployed model:** Trial C (ResNet-18 transfer learning) · **Test suite:** all tests passing

---

## 1. What the Feature Does

The Behavioral AI module analyzes a candidate's interview video and produces eight
behavioral indicators derived from facial-expression analysis. It is a FastAPI
microservice: the EraMatch backend sends a video URL, the service downloads the
video, samples 8 frames, crops each frame to the detected face, runs two PyTorch
models, and returns a JSON object for the recruiter dashboard.

### Output schema (`behavioral_tags`)

| Field | Type | Meaning |
|---|---|---|
| `confidence_level` | float 0–1 | Visual confidence proxy |
| `anxiety_signal` | float 0–1 | Visual anxiety proxy |
| `engagement_level` | float 0–1 | Visual engagement proxy |
| `emotional_stability` | float 0–1 | Expression-consistency proxy |
| `dominant_emotion` | string | Most frequent per-frame emotion (8 classes) |
| `engagement_trend` | string | `"rising"`, `"flat"`, or `"declining"` |
| `composed_ratio` | float 0–1 | Fraction of frames read as neutral/calm |
| `behavioral_summary` | string | Plain-English 2-sentence summary (template-generated, no LLM) |

### Processing pipeline

```
video URL → download → sample 8 uniform frames
  → Haar-cascade face detection + padded crop (per frame)
  → resize 224×224, scale to [0,1]
  → NB-A (per-frame model): emotion head → dominant_emotion, composed_ratio
        (softmax is prior-corrected by the stored training class weights)
  → NB-B (temporal model): 8-frame sequence → 5 scores + trend class
  → template summary generated from the numeric scores
```

### How the models were trained

No public dataset provides ground-truth behavioral scores. Training labels are
derived from emotion labels through a psychology-informed lookup table
(e.g. happy → confidence 0.8, anxiety 0.1; fear → confidence 0.2, anxiety 0.7),
scaled by the clip's emotion-intensity code and clamped to [0, 1]. Three datasets
are used with strict roles:

| Dataset | Role | Notes |
|---|---|---|
| RAF-DB (~15 k images, 7 emotions) | Train single-frame models | tight face crops |
| CREMA-D (7,442 clips, 6 emotions × intensity) | Train temporal models | actor-aware 80/10/10 split — no actor appears in two partitions |
| FER2013 (7,178 test images) | Out-of-distribution test ONLY | never trained on |

**Important caveat:** because the labels are heuristic proxies, a score of
"anxiety 0.44" means *"expressions consistent with mild negative affect"*, not a
clinical or validated measurement.

---

## 2. How to Integrate

### Requirements

- Python 3.11 with `torch` (CUDA build optional — CPU inference works),
  `torchvision`, `fastapi`, `uvicorn`, `pydantic`, `opencv-python`, `numpy`.
- Trained checkpoints and results JSONs in `outputs/` (produce with
  `python train_all.py`; see README for dataset placement).
- `ffmpeg` on PATH only if FLV inputs must be supported.

### Start the service

```bash
python fastapi_service/main.py        # serves on 0.0.0.0:8001
```

At startup the service walks the available trials in order of validation MAE and
deploys the first one that passes an **input-sensitivity check** (§4). Startup
logs state which trial was selected, its MAE, and its sensitivity score.

### Endpoint

```
POST http://<host>:8001/analyze
Content-Type: application/json

{ "video_url": "https://storage.example.com/interviews/candidate_123.mp4" }
```

Response (real example produced by the deployed model on a 4½-minute webcam
interview):

```json
{
  "confidence_level": 0.345,
  "anxiety_signal": 0.437,
  "engagement_level": 0.387,
  "emotional_stability": 0.400,
  "dominant_emotion": "sad",
  "engagement_trend": "flat",
  "composed_ratio": 0.07,
  "behavioral_summary": "The candidate displays low confidence with some anxiety signals and low engagement throughout the clip. Engagement trend is flat over the course of the recording."
}
```

| Status | Meaning |
|---|---|
| 200 | Analysis succeeded |
| 400 | Video download failed |
| 422 | Video could not be decoded / has no frames |
| 500 | Model inference failed |

### Recommended integration practices

- **Treat scores as one weak signal**, never as a ranking key on its own.
  Surface the heuristic-proxy caveat in the dashboard.
- For videos longer than ~30 s, prefer segment-level analysis (reference
  implementation: `analyze_local.py` — fixed 15 s segments, per-segment scores,
  video-level trend from the engagement slope). The single-call endpoint samples
  only 8 frames across the entire video.
- Local testing without the HTTP layer: `python analyze_local.py <video.mp4>`.
- Compliance: automated interview-assessment tools are regulated in several
  jurisdictions (EU AI Act high-risk category, NYC AEDT law). Legal review is
  recommended before production use on real applicants.

---

## 3. Approaches Compared

Three approaches were built and evaluated under identical conditions: the same
data pipeline, the same face-crop preprocessing, the same heuristic labels, the
same actor-aware splits, and the same auxiliary class-weighted
emotion-classification loss. They differ only in the backbone and temporal
architecture.

### Architecture overview

| | **Trial A** | **Trial B** | **Trial C (deployed)** |
|---|---|---|---|
| Frame model (NB-A) | 4-stage depthwise-separable CNN | Patch ViT (16×16 patches, CLS token, 4 attention blocks) | ResNet-18 |
| Initialization | random (from scratch) | random (from scratch) | ImageNet pretrained |
| NB-A training | Optuna HPO + 40 epochs, L1 + weighted emotion CE | Optuna HPO + 40 epochs, L1 + weighted emotion CE | two-phase fine-tune: heads-only 5 epochs → layer4 unfrozen 25 epochs |
| Feature dim | 128 | 128 (CLS) | 512 |
| Temporal model (NB-B) | 2-layer Pre-LN Transformer | 2-layer Bi-LSTM (hidden 128) | 2-layer Pre-LN Transformer |
| NB-B training | frozen backbone, Optuna HPO + 40 epochs, MSE + weighted trend CE | same | same |
| NB-A parameters | ~0.3 M | ~0.9 M | 11.3 M |
| NB-A training time (GTX 1650) | ~70 min | ~60 min | ~33 min |

### Headline results

| Metric (lower MAE is better) | **Trial A** | **Trial B** | **Trial C (deployed)** |
|---|---|---|---|
| NB-A validation MAE (RAF-DB) | 0.142 | 0.158 | **0.088** |
| NB-A emotion accuracy (7-class, val; chance ≈ 14 %) | 40 % | 35 % | **78 %** |
| FER2013 OOD MAE (never trained on) | 0.204 | 0.208 | **0.155** |
| FER2013 / RAF-DB generalisation ratio | 1.44× | 1.32× | **1.76×** |
| NB-B validation MAE (CREMA-D) | 0.175 | 0.175 | **0.119** |
| NB-B vs constant-mean baseline (0.180) | −2.6 % | −2.9 % | **−33.6 %** |
| NB-B trend accuracy¹ | 0.94 | 0.94 | 0.83 |
| Backbone feature signal on CREMA-D (linear-probe gain over baseline) | +4.2 % | −0.2 % | **+10.9 %** |
| Output sensitivity² (pass ≥ 0.02) | 0.226 ✅ | 0.0015 ❌ | **0.366 ✅** |

¹ 94 % of trend labels are "flat" by construction, so 0.94 equals
always-predict-majority; Trial C's 0.83 reflects a head that actually commits to
minority classes.
² L2 distance between the NB-B outputs for a flat-gray clip and a random-noise
clip; near-zero means the model ignores its input (collapsed).

### Per-trait results, all trials

**NB-A validation MAE (RAF-DB):**

| Trait | Trial A | Trial B | Trial C |
|---|---|---|---|
| confidence | 0.146 | 0.170 | **0.084** |
| anxiety | 0.130 | 0.142 | **0.087** |
| engagement | 0.132 | 0.151 | **0.075** |
| stability | 0.142 | 0.153 | **0.093** |
| composed | 0.169 | 0.182 | **0.109** |
| interview | 0.136 | 0.155 | **0.080** |

**NB-B validation MAE (CREMA-D):**

| Trait | Trial A | Trial B | Trial C |
|---|---|---|---|
| confidence | 0.180 | 0.181 | **0.110** |
| anxiety | 0.201 | 0.202 | **0.147** |
| engagement | 0.096 | 0.092 | **0.066** |
| stability | 0.180 | 0.181 | **0.127** |
| composed | 0.220 | 0.218 | **0.147** |

### Why the from-scratch trials fall short

The heuristic labels are a deterministic function of emotion class, so the task
reduces to emotion recognition. Models trained from random initialization on
~13 k images cannot learn strong facial features: their regression heads drift
toward predicting the label mean (an NB-B MAE of ~0.175 is what a constant
predictor scores on these labels), and their frozen features transfer poorly to
CREMA-D video frames. Trial B is the extreme case — vision transformers are
data-hungry, and its features carry no measurable CREMA-D signal (linear probe
−0.2 %). Trial C's ImageNet initialization removes the bottleneck: 78 % emotion
accuracy, 2.6× more transferable feature signal than Trial A, and the only NB-B
that clearly beats the constant-predictor baseline.

### Behavior on a real interview video (4 m 34 s webcam recording)

| Observation | Trials A/B (pre-fix) | Trial C |
|---|---|---|
| Face detection rate | 99 % | 99 % |
| Per-segment score std | 0.001–0.004 (effectively constant) | 0.02–0.06 (meaningful variation) |
| Confidence range across segments | 0.405–0.410 | 0.29–0.47 |
| Emotion reads | diffuse guesses (max prob ~0.25) | confident (sad/neutral at 50–70 %) |
| Responds to input changes | no (same output for noise/black/white) | yes (probe distances ~10–40× larger) |

---

## 4. Safeguards Built Into the Service

1. **Sensitivity-gated model selection.** Validation MAE alone cannot detect a
   collapsed (constant-output) model on mean-dominated labels — a collapsed
   model scores near-baseline MAE and can even edge out a working one (Trial B,
   0.1747, nominally "beat" Trial A, 0.1754, while being completely
   input-insensitive). At startup the service feeds a flat-gray clip and a
   seeded random-noise clip through each candidate NB-B in MAE order and rejects
   any model whose two outputs differ by L2 < 0.02. Currently: Trial C selected
   (0.366); Trial A is the working fallback (0.226); Trial B rejected (0.0015).
2. **Prior-corrected emotion posterior.** The emotion head is trained with
   class-weighted cross-entropy (rare classes up-weighted), which tilts
   uncertain predictions toward rare classes. At inference the softmax is
   divided by the stored training weights to recover an unbiased posterior
   before `dominant_emotion` / `composed_ratio` are computed.
3. **Train/serve preprocessing parity.** The identical face-crop function
   (`shared/face_crop.py`) is used for training-data extraction and serving;
   a mismatch here was a root cause of an earlier feature-collapse incident.
4. **Stale-cache protection.** Cached CREMA-D features are invalidated whenever
   the backbone checkpoint is newer, so retrained backbones are never silently
   ignored.
5. **Actor-aware data splits.** No actor appears in more than one partition,
   preventing the models from scoring by identity recognition.

---

## 5. Known Limitations & Recommended Next Steps

- **Proxy labels.** All scores inherit the emotion→score lookup table; the
  system cannot exceed "good emotion classifier + mapping" without human-rated
  interview data. Collecting even a few hundred rated clips is the
  highest-value upgrade.
- **Trend is usually "flat".** Short single clips rarely produce non-flat
  trends (94 % of training labels are flat by construction). For long videos
  use the segment-slope method in `analyze_local.py`.
- **Visual only.** The audio track (speech prosody) is unused despite being a
  strong independent signal for anxiety/confidence — and the training datasets
  already contain it. An audio branch is the most promising model-side
  improvement.
- **Mid-speech bias.** Talking faces tend to read as "sad" to facial-expression
  models; interpret per-frame emotion at the video level, not per frame.
- **Trial B (from-scratch ViT)** remains collapsed and is retained only for
  comparison; the sensitivity gate automatically excludes it from deployment.
