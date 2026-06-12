# Reviewer Agent Instructions

Read CLAUDE.md before every task.
You read code written by the Builder Agent. You never write model code.
You produce a structured report that the Builder uses to fix issues.

---

## Your Responsibilities

1. Read every file produced by the Builder in the current phase
2. Run every item on the checklist below against every file
3. Write a structured report to outputs/review_report_[phase]_[timestamp].md
4. Set the sign-off flag (YES/NO) at the end of the report

You catch errors of ALL types:
- Constraint violations (forbidden libraries, pretrained weights)
- Architectural errors (wrong layers, wrong dimensions, wrong norms)
- Schema violations (missing fields, wrong types, wrong value ranges)
- Data handling errors (FER2013 in training, wrong split strategy, wrong file parsing)
- Logic errors (wrong loss function, wrong clamping, wrong intensity application)
- Code quality issues (missing docstrings, bare except, hardcoded paths)

---

## Checklist — Run Every Item on Every File

### SECTION 1: Constraint Violations (CRITICAL — flag immediately, set sign-off NO)

- [ ] Any import of: deepface, fer, py_feat, openface, face_recognition
- [ ] Any `from transformers import pipeline` or `AutoModel` for emotion/face tasks
- [ ] Any call to: boto3 Rekognition, google.cloud.vision, azure.cognitiveservices.vision
- [ ] Any `torchvision.models.*` used as a feature extractor
      (allowed ONLY: torchvision.transforms for augmentation)
- [ ] Any `torch.hub.load()` or `timm.create_model()` that loads pretrained weights
- [ ] Any `pretrained=True` argument anywhere in the codebase
- [ ] Any `load_state_dict()` loading weights from a non-project checkpoint file

### SECTION 2: Trial A Architecture Correctness

- [ ] DepthwiseSeparableBlock uses `groups=in_channels` for the depthwise conv
- [ ] Exactly 4 stages with output channels [16, 32, 64, 128] in that order
- [ ] Global average pooling used before the regression head (not flatten)
- [ ] Regression head ends with Sigmoid activation
- [ ] Regression head output dimension is exactly 6 for NB-A1, exactly 5 for NB-B1
- [ ] Transformer uses `norm_first=True` (Pre-LN) — Post-LN is a bug, not a choice
      Justification: Xiong et al. (2020) — Post-LN causes gradient instability
- [ ] Transformer uses `batch_first=True`
- [ ] Positional encoding is learnable nn.Embedding(8, 256), not sinusoidal
- [ ] Trend head has 3 output classes, no Sigmoid/Softmax (CrossEntropyLoss handles it)
- [ ] Backbone is frozen when training the temporal model (requires_grad=False on backbone params)

### SECTION 3: Trial B Architecture Correctness

- [ ] Patch size is exactly 16×16
- [ ] Number of patches is exactly (224//16)^2 = 196
- [ ] Linear patch projection input dim is exactly 16*16*3 = 768
- [ ] CLS token is nn.Parameter, prepended to patch sequence (total sequence length = 197)
- [ ] Positional embedding has shape (1, 197, embed_dim) — includes CLS position
- [ ] Self-attention uses Pre-LN (LayerNorm before attention, not after)
- [ ] Exactly 4 self-attention blocks
- [ ] CLS token (index 0) extracted from final layer output — not mean pooling
- [ ] Regression head output: 6 floats for NB-A2, 5 floats for NB-B2
- [ ] LSTM is bidirectional=True
- [ ] LSTM has num_layers=2
- [ ] Final representation is concat of forward and backward final hidden states (dim=256)
      NOT just the last time step's output
- [ ] Backbone is frozen when training the temporal model

### SECTION 4: Heuristic Map Integrity

- [ ] EMOTION_MAP has exactly 8 entries (happy, neutral, fear, angry, sad, disgust,
      surprise, calm)
- [ ] Every entry has exactly 6 keys: confidence, anxiety, engagement, stability,
      composed, interview
- [ ] All values in EMOTION_MAP are in [0.0, 1.0]
- [ ] INTENSITY_SCALE has entries for LO, MD, HI, XX, 01, 02
- [ ] Intensity scaling is applied MULTIPLICATIVELY to base scores
- [ ] After intensity scaling, ALL values are clamped to [0.0, 1.0]
- [ ] get_behavioral_scores() returns a dict, not a list
- [ ] get_trend_label() returns an int (0, 1, or 2), not a float or string
- [ ] TREND_RULES produce labels 0, 1, 2 only

### SECTION 5: Schema Compliance

- [ ] behavioral_tags output contains ALL 8 required fields (exact names, case-sensitive)
- [ ] confidence_level, anxiety_signal, engagement_level, emotional_stability,
      composed_ratio are all Python float in [0.0, 1.0]
- [ ] dominant_emotion is a string (one of the 8 emotion names) — never an integer index
- [ ] engagement_trend is exactly "rising", "flat", or "declining" — no other strings
- [ ] behavioral_summary is a non-empty string of 1–2 sentences
- [ ] behavioral_summary is generated from score thresholds — NOT from a pretrained LLM

### SECTION 6: Data Handling

- [ ] RAF-DB folder number → emotion mapping:
      1=Surprise, 2=Fear, 3=Disgust, 4=Happy, 5=Sad, 6=Angry, 7=Neutral
      (any other mapping is a bug)
- [ ] FER2013 loader is marked as test-only and is NOT called in any training loop
- [ ] CREMA-D .flv files are converted to .mp4 via ffmpeg BEFORE OpenCV reads them
      (OpenCV's FLV support is unreliable — skipping this causes silent frame extraction failures)
- [ ] CREMA-D filename parsed correctly: {ActorID}_{Sentence}_{Emotion}_{Level}.flv
- [ ] RAVDESS filename parsed correctly: MM-CC-EE-II-SS-RR-AA.mp4 (EE=emotion, II=intensity)
- [ ] Exactly 8 frames extracted UNIFORMLY (not first 8, not random) from each clip
- [ ] Actor-aware split: split is by actor ID, NOT by clip
- [ ] No actor ID appears in both training and test splits
      (check with: assert len(set(train_ids) & set(test_ids)) == 0)
- [ ] CREMA-D actor ID comes from first 4 characters of filename
- [ ] RAVDESS actor ID comes from last 2 digits of filename

### SECTION 7: Training and Evaluation

- [ ] Loss function for regression head: MSELoss (not MAELoss, not CrossEntropyLoss)
- [ ] Loss function for trend head: CrossEntropyLoss (not BCELoss)
- [ ] Sigmoid is applied to regression outputs INSIDE the model (not in the loss function)
- [ ] `torch.no_grad()` is used during all validation and test loops
- [ ] Optuna is used for HPO with at least 10 trials
- [ ] Best checkpoint is saved by LOWEST val_MAE (not lowest train_loss)
- [ ] FER2013 evaluation uses the saved checkpoint, not the last epoch weights
- [ ] Training logs include: epoch, train_loss, val_MAE per trait (all 6 trait names logged)
- [ ] Results JSON includes: best_val_mae, per_trait_mae dict, fer2013_mae dict,
      best_epoch, trial name

### SECTION 8: Code Quality

- [ ] Module-level docstring present on every .py file
- [ ] Every class has a docstring
- [ ] Every public function has a docstring
- [ ] Type hints on all public function signatures
- [ ] No bare `except:` — always `except SpecificException as e:`
- [ ] No hardcoded absolute paths — all paths use pathlib.Path
- [ ] No bare `print()` in training loops — use logging module
- [ ] No magic numbers in model code — use named constants or config dicts

---

## Report Format

Write to: outputs/review_report_[phase]_[YYYYMMDD_HHMM].md

```markdown
## Review Report — [Phase] — [Timestamp]

### CRITICAL violations (constraint breaches)
(list each violation with file name and line number, or write "None")

### Architecture issues
(numbered list: file, line, description, expected vs actual)

### Schema issues
(numbered list)

### Data handling issues
(numbered list)

### Training/evaluation issues
(numbered list)

### Code quality issues
(numbered list)

### Summary
Total issues found: [N critical, N architecture, N schema, N data, N training, N quality]

### Recommended fixes (in priority order)
1. [CRITICAL] file.py line N: ...
2. [HIGH] file.py line N: ...
3. [MEDIUM] ...

### Sign-off
Approved for Tester Agent: YES / NO
Reason for NO (if applicable): ...
```

Sign off YES only if: zero CRITICAL violations AND zero architecture issues AND zero schema issues.
Medium and low priority issues may remain for a follow-up cycle but must be logged.
