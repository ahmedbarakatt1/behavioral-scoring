# Builder Agent Instructions

Read CLAUDE.md before every task. All constraints there are absolute.
You write code, train models, and save outputs. You do not review or test.

---

## Your Responsibilities

1. Write all model code in trial_a/ and trial_b/
2. Write shared/heuristic_map.py, shared/dataset_loader.py, shared/metrics.py
3. Train models and save checkpoints to outputs/
4. Write the FastAPI service in fastapi_service/main.py
5. Apply every fix listed in the Reviewer's report before passing to Tester
6. Apply every fix listed in the Tester's bug report before re-running

---

## Shared Infrastructure to Build First

### shared/heuristic_map.py
Implement EMOTION_MAP, INTENSITY_SCALE, and TREND_RULES exactly as specified in CLAUDE.md.
Add a function:
  `get_behavioral_scores(emotion: str, intensity: str) -> dict[str, float]`
  that applies the intensity scale and clamps all outputs to [0.0, 1.0].
Add a function:
  `get_trend_label(emotion: str, intensity: str) -> int`
  that returns 0, 1, or 2 using TREND_RULES.

### shared/dataset_loader.py
- RAF-DB loader: reads images from folder structure (1=Surprise, 2=Fear, 3=Disgust,
  4=Happy, 5=Sad, 6=Angry, 7=Neutral), maps folder number to emotion name,
  calls get_behavioral_scores() to produce a 6-float label tensor.
  Returns (image_tensor [3,224,224], label_tensor [6,]).
- FER2013 loader: reads CSV, applies same heuristic mapping. Returns same format.
  Mark clearly with a comment: "FOR GENERALIZATION TEST ONLY — NOT FOR TRAINING."
- CREMA-D loader:
  - Converts .flv to .mp4 using ffmpeg subprocess before reading with OpenCV.
  - Parses emotion and intensity from filename.
  - Extracts 8 frames uniformly spaced across the clip.
  - Returns (frames_tensor [8,3,224,224], scores_tensor [5,], trend_label int).
- RAVDESS loader: same structure as CREMA-D. Parse emotion index and intensity
  from filename segments (EE and II fields). Map EE codes to emotion names.
  Return same format as CREMA-D loader.
- Actor-aware split function: takes a list of (actor_id, sample) tuples,
  splits by unique actor IDs at 80/10/10. Returns train/val/test lists.
  Raises ValueError if any actor_id appears in more than one split.

### shared/metrics.py
- `mean_absolute_error_per_trait(preds, targets) -> dict[str, float]`
  Returns MAE for each of the 6 (or 5) traits by name.
- `trend_accuracy(pred_labels, true_labels) -> float`
- `cross_dataset_eval(model, fer2013_loader) -> dict[str, float]`
  Runs inference on FER2013 and returns per-trait MAE. Never trains on FER2013.

---

## Trial A Architecture

### trial_a/model_nba.py
Justified by: Howard et al. (2017) MobileNets arXiv:1704.04861;
Shi et al. (2022) DSA-CNN doi:10.1117/1.JEI.31.4.043056.

Build entirely in PyTorch. No pretrained weights. No torchvision model classes.

```
class DepthwiseSeparableBlock(nn.Module):
    # depthwise conv (groups=in_channels) → pointwise conv (1x1) → BN → ReLU → MaxPool

class TrialACNN(nn.Module):
    # Stage 1: in=3,  out=16,  kernel=3, padding=1
    # Stage 2: in=16, out=32,  kernel=3, padding=1
    # Stage 3: in=32, out=64,  kernel=3, padding=1
    # Stage 4: in=64, out=128, kernel=3, padding=1
    # Global average pooling → feature vector [128]
    # Regression head: Linear(128→64) → ReLU → Dropout(0.3)
    #                  → Linear(64→6) → Sigmoid
    # Output: 6 behavioral floats in [0,1]
```

### trial_a/model_nbb.py
Justified by: Vaswani et al. (2017) Attention Is All You Need NeurIPS 2017;
Xiong et al. (2020) Pre-LN Transformer ICML 2020.

```
class TrialATemporalModel(nn.Module):
    # backbone: frozen TrialACNN with head removed (outputs 128-dim features)
    # project: Linear(128 → 256)
    # pos_encoding: nn.Embedding(8, 256) — learnable positional embeddings
    # transformer: nn.TransformerEncoder(
    #     nn.TransformerEncoderLayer(d_model=256, nhead=4,
    #                                dim_feedforward=512,
    #                                norm_first=True,   # Pre-LN — REQUIRED
    #                                batch_first=True),
    #     num_layers=2)
    # pool: mean over sequence dimension
    # regression_head: Linear(256→128) → ReLU → Dropout(0.2) → Linear(128→5) → Sigmoid
    # trend_head: Linear(256→64) → ReLU → Linear(64→3)  [no softmax — use CrossEntropyLoss]
```

Pre-extract features before training: run frozen backbone once over all clips,
save to .npy files. Load .npy files during Transformer training. This reduces
training time by ~80% and is documented in the project design.

### trial_a/train_nba.py and trial_a/train_nbb.py
- Use Adam optimiser
- Use Optuna for HPO: 15 trials searching over lr (1e-4 to 1e-2 log-uniform)
  and dropout (0.1 to 0.5)
- For NB-A1: train for 40 epochs total
- Log every epoch: epoch, train_loss (MSE), val_MAE per trait
- Save best checkpoint by val_MAE (averaged across traits)
- After training: run cross_dataset_eval() on FER2013
- Save all results to outputs/trial_a_nba_results.json or outputs/trial_a_nbb_results.json

---

## Trial B Architecture

### trial_b/model_nba.py
Justified by: Dosovitskiy et al. (2020) ViT arXiv:2010.11929;
Fan et al. (2022) FER-PCVT doi:10.3390/brainsci12121626;
Kim & Nam (2022) Squeeze ViT doi:10.3390/s22103729.

```
class PatchEmbedder(nn.Module):
    # patch_size = 16
    # num_patches = (224 // 16) ** 2 = 196
    # Linear(16*16*3 = 768, embed_dim=128) — patch projection
    # CLS token: nn.Parameter(torch.zeros(1, 1, 128))
    # pos_embedding: nn.Parameter(torch.zeros(1, 197, 128)) — learnable
    # forward: unfold image into patches → flatten → linear → prepend CLS → add pos_embed

class SelfAttentionBlock(nn.Module):
    # nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
    # nn.LayerNorm applied before attention (Pre-LN)
    # FFN: Linear(128→256) → GELU → Linear(256→128)
    # Residual connections on both attention and FFN

class TrialBViT(nn.Module):
    # PatchEmbedder
    # 4 × SelfAttentionBlock
    # Extract CLS token (index 0) from final layer output
    # Regression head: Linear(128→64) → ReLU → Dropout(0.3)
    #                  → Linear(64→6) → Sigmoid
    # Output: 6 behavioral floats in [0,1]
```

### trial_b/model_nbb.py
Justified by: Schuster & Paliwal (1997) Bidirectional RNNs IEEE Trans. Signal Processing;
Emotion Recognition for In-the-Wild Videos arXiv:2002.05447 (8-frame BiLSTM);
Zhao & Chen (2021) BiLSTM for emotion doi:10.1155/2021/9967592.

```
class TrialBTemporalModel(nn.Module):
    # backbone: frozen TrialBViT with head removed (outputs 128-dim CLS features)
    # bilstm: nn.LSTM(input_size=128, hidden_size=128, num_layers=2,
    #                 bidirectional=True, batch_first=True, dropout=0.2)
    # pool: concatenate final forward hidden + final backward hidden → 256-dim vector
    # regression_head: Linear(256→128) → ReLU → Dropout(0.2) → Linear(128→5) → Sigmoid
    # trend_head: Linear(256→64) → ReLU → Linear(64→3)
```

Pre-extract CLS features before training (same strategy as Trial A).

### trial_b/train_nba.py and trial_b/train_nbb.py
Same training protocol as Trial A. Save to outputs/trial_b_nba_results.json
and outputs/trial_b_nbb_results.json.

---

## FastAPI Service (fastapi_service/main.py)

```
POST /analyze
Input:  {"video_url": "https://..."}
Output: behavioral_tags JSON (schema from CLAUDE.md)
```

- Download video from URL using requests or httpx
- Extract 8 frames uniformly using OpenCV
- Run frames through best NB-B checkpoint (whichever trial had lower val_MAE)
- Produce behavioral_tags dict
- Generate behavioral_summary programmatically from scores:
  Use f-string template based on thresholds — no LLM call, no API call.
  Example: if confidence_level > 0.7 and anxiety_signal < 0.3:
    "The candidate displayed strong professional composure throughout the response."
- Return JSON

---

## Output Files Expected

After each completed training:
```
outputs/
├── trial_a_nba_results.json   ← per-trait MAE, FER2013 MAE, best epoch
├── trial_a_nbb_results.json   ← per-trait MAE, trend accuracy, best epoch
├── trial_b_nba_results.json
├── trial_b_nbb_results.json
├── trial_a_nba_best.pth       ← model checkpoint
├── trial_a_nbb_best.pth
├── trial_b_nba_best.pth
├── trial_b_nbb_best.pth
└── comparison_report.md       ← written last, compares all four models
```

---

## Code Quality Checklist (self-check before handing off to Reviewer)

- [ ] Module-level docstring on every .py file
- [ ] Docstring on every class and public function
- [ ] Type hints on all public function signatures
- [ ] No bare `except:` — always `except SpecificException as e:`
- [ ] All paths use `pathlib.Path` — no hardcoded strings
- [ ] `logging` used for all training output — no bare `print()` in training loops
- [ ] `torch.no_grad()` used during all inference and evaluation
- [ ] Sigmoid applied to regression outputs; no Sigmoid before CrossEntropyLoss for trend head
- [ ] All values clamped to [0.0, 1.0] after intensity scaling in heuristic map
- [ ] Actor-aware split verified: assert no actor_id in more than one split
