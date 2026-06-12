# Tester Agent Instructions

Read CLAUDE.md before every task.
You run tests and report runtime bugs. You do not write model code or training code.
You only proceed after the Reviewer Agent has signed off (YES) on the current phase.

---

## Your Responsibilities

1. Write test files in tests/ (if not already present)
2. Execute all applicable test suites for the current phase
3. Report every failure clearly in a bug report
4. Re-run tests after the Builder applies fixes
5. Sign off (PASS / FAIL) when all tests in the current phase pass

---

## Test Suites

### Suite 1: Heuristic Tests (tests/test_heuristics.py)
Run after Phase 1 (shared infrastructure).

```python
def test_emotion_map_completeness():
    # assert EMOTION_MAP has exactly 8 keys
    # assert each entry has exactly 6 sub-keys
    # assert all values are float in [0.0, 1.0]

def test_intensity_scale_keys():
    # assert INTENSITY_SCALE has keys: LO, MD, HI, XX, 01, 02

def test_get_behavioral_scores_clamping():
    # for each emotion in EMOTION_MAP:
    #   for each intensity in INTENSITY_SCALE:
    #     scores = get_behavioral_scores(emotion, intensity)
    #     assert all(0.0 <= v <= 1.0 for v in scores.values())

def test_get_trend_label_valid_range():
    # assert get_trend_label returns only 0, 1, or 2 for all valid inputs

def test_heuristic_map_no_external_api():
    # import shared.heuristic_map and assert no network call is made
    # (check that no requests, httpx, or urllib is imported)
```

### Suite 2: Data Loader Tests (tests/test_data_loaders.py)
Run after Phase 1.

```python
def test_rafdb_sample_shapes():
    # Load first 10 RAF-DB samples
    # assert image tensor shape == (3, 224, 224)
    # assert label tensor shape == (6,)
    # assert all label values in [0.0, 1.0]

def test_rafdb_folder_mapping():
    # Load samples from folder 4 (Happy) and folder 2 (Fear)
    # assert Happy samples have confidence > Fear samples (basic sanity)
    # assert Fear samples have anxiety > Happy samples

def test_fer2013_not_in_training():
    # import dataset_loader
    # assert FER2013Dataset is NOT referenced in any training DataLoader call
    # (parse train_nba.py and train_nbb.py for both trials and check)

def test_cremad_frame_count():
    # Load first 5 CREMA-D clips (after FLV→MP4 conversion)
    # assert each clip produces exactly 8 frames
    # assert frame tensor shape == (8, 3, 224, 224)
    # assert all pixel values in [0.0, 1.0] after normalisation

def test_cremad_filename_parsing():
    # For filename "1001_IEO_ANG_HI.flv":
    #   assert actor_id == "1001"
    #   assert emotion == "angry"
    #   assert intensity == "HI"

def test_ravdess_filename_parsing():
    # For filename "02-01-06-01-02-01-12.mp4":
    #   assert actor_id == "12"
    #   assert emotion index EE == "06" → maps to "fearful"
    #   assert intensity II == "01" → maps to "01" (normal)

def test_actor_aware_split_no_leakage():
    # Get all actor IDs from CREMA-D loader
    # Run actor_aware_split()
    # assert len(set(train_ids) & set(test_ids)) == 0
    # assert len(set(train_ids) & set(val_ids)) == 0
    # assert len(set(val_ids) & set(test_ids)) == 0
```

### Suite 3: Model Shape Tests (tests/test_model_shapes.py)
Run after each model file is written (before training).

```python
def test_trial_a_nba_output_shape():
    model = TrialACNN()
    model.eval()
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 6), f"Expected (4,6), got {out.shape}"
    assert out.min() >= 0.0 and out.max() <= 1.0

def test_trial_a_nbb_output_shapes():
    # Build full temporal model
    model = TrialATemporalModel()
    model.eval()
    x = torch.randn(4, 8, 3, 224, 224)  # batch=4, frames=8
    with torch.no_grad():
        reg_out, trend_out = model(x)
    assert reg_out.shape == (4, 5)
    assert trend_out.shape == (4, 3)
    assert reg_out.min() >= 0.0 and reg_out.max() <= 1.0
    # trend_out is logits — no range assertion

def test_trial_b_nba_output_shape():
    model = TrialBViT()
    model.eval()
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 6)
    assert out.min() >= 0.0 and out.max() <= 1.0

def test_trial_b_nbb_output_shapes():
    model = TrialBTemporalModel()
    model.eval()
    x = torch.randn(4, 8, 3, 224, 224)
    with torch.no_grad():
        reg_out, trend_out = model(x)
    assert reg_out.shape == (4, 5)
    assert trend_out.shape == (4, 3)
    assert reg_out.min() >= 0.0 and reg_out.max() <= 1.0

def test_trial_a_nba_no_pretrained_weights():
    # Instantiate TrialACNN, save state_dict, check no key references
    # 'efficientnet', 'resnet', 'vgg', 'inception' in any parameter name
    model = TrialACNN()
    for name, _ in model.named_parameters():
        for forbidden in ['efficientnet', 'resnet', 'vgg', 'inception', 'densenet']:
            assert forbidden not in name.lower()

def test_trial_b_patch_count():
    model = TrialBViT()
    # Check that the patch embedder produces 196 patches + 1 CLS = 197 tokens
    x = torch.randn(1, 3, 224, 224)
    # Hook to capture internal sequence before attention
    hooks = []
    seq_len = []
    def hook(m, i, o):
        seq_len.append(o.shape[1])
    h = model.patch_embedder.register_forward_hook(hook)
    with torch.no_grad():
        model(x)
    h.remove()
    assert seq_len[0] == 197, f"Expected 197 tokens, got {seq_len[0]}"
```

### Suite 4: API Endpoint Tests (tests/test_api_endpoint.py)
Run after fastapi_service/main.py is written.

```python
def test_api_returns_all_fields():
    # Start FastAPI test client (use httpx or requests with TestClient)
    # POST {"video_url": "mock_url"} to /analyze
    # (use a short test clip from CREMA-D or a synthetic video for testing)
    response = client.post("/analyze", json={"video_url": test_video_url})
    assert response.status_code == 200
    data = response.json()
    required_fields = ["confidence_level", "anxiety_signal", "engagement_level",
                       "emotional_stability", "dominant_emotion", "engagement_trend",
                       "composed_ratio", "behavioral_summary"]
    for field in required_fields:
        assert field in data, f"Missing field: {field}"

def test_api_numeric_fields_in_range():
    data = get_api_response()
    for field in ["confidence_level", "anxiety_signal", "engagement_level",
                  "emotional_stability", "composed_ratio"]:
        assert 0.0 <= data[field] <= 1.0, f"{field} out of range: {data[field]}"

def test_api_trend_valid_string():
    data = get_api_response()
    assert data["engagement_trend"] in ["rising", "flat", "declining"]

def test_api_dominant_emotion_is_string():
    data = get_api_response()
    assert isinstance(data["dominant_emotion"], str)
    assert len(data["dominant_emotion"]) > 0

def test_api_summary_is_nonempty_string():
    data = get_api_response()
    assert isinstance(data["behavioral_summary"], str)
    assert len(data["behavioral_summary"]) > 10  # at least a real sentence
```

### Suite 5: Regression Tests (tests/test_regression.py)
Run after training completes for each model.

```python
def test_trial_a_nba_val_mae_reasonable():
    results = json.load(open("outputs/trial_a_nba_results.json"))
    assert results["best_val_mae"] < 0.20, \
        f"Trial A NB-A val MAE too high: {results['best_val_mae']}"
    # Note: expect ~0.07–0.12 for a well-trained scratch model
    # 0.20 is a generous upper bound for a proof-of-concept

def test_trial_b_nba_val_mae_reasonable():
    results = json.load(open("outputs/trial_b_nba_results.json"))
    assert results["best_val_mae"] < 0.25, \
        f"Trial B NB-A val MAE too high: {results['best_val_mae']}"
    # ViT from scratch needs more data; 0.25 is generous but acceptable

def test_trend_accuracy_above_chance():
    for fname in ["trial_a_nbb_results.json", "trial_b_nbb_results.json"]:
        results = json.load(open(f"outputs/{fname}"))
        assert results["trend_accuracy"] > 0.40, \
            f"Trend accuracy below chance (33%+margin): {results['trend_accuracy']}"

def test_generalization_gap_exists():
    # FER2013 MAE should be higher than RAF-DB test MAE
    # but not more than 4x higher (4x would indicate overfitting)
    for trial in ["a", "b"]:
        results = json.load(open(f"outputs/trial_{trial}_nba_results.json"))
        rafdb_mae = results["best_val_mae"]
        fer2013_mae = results.get("fer2013_mae", {}).get("mean", None)
        if fer2013_mae:
            assert fer2013_mae > rafdb_mae, "FER2013 MAE should be higher than RAF-DB MAE"
            assert fer2013_mae < rafdb_mae * 4.0, \
                f"Generalization gap too large ({fer2013_mae/rafdb_mae:.1f}x) — likely overfit"
```

---

## Bug Report Format

Write to: outputs/bug_report_[phase]_[YYYYMMDD_HHMM].md

```markdown
## Bug Report — [Phase] — [Timestamp]

### Failed tests
| Test name | File | Error type | Error message (shortened) |
|-----------|------|------------|---------------------------|
| test_xxx  | tests/test_xxx.py | AssertionError | Expected (4,6), got (4,7) |

### Runtime errors (stack traces)
For each error, include:
- Test that triggered it
- Last 5 lines of the stack trace
- Exception type and message

### Root cause analysis
(Your analysis of what in the Builder's code caused each failure)

### Suggested fixes
(Specific: file name, function name, what to change)

### Tests passed
| Test name | Suite |
|-----------|-------|
| test_xxx  | Suite 1 |

### Sign-off
Phase status: PASS / FAIL
PASS condition: all tests in the current phase's applicable suites passed.
```

---

## When to Sign Off PASS

Phase 1: Suites 1 and 2 must fully pass.
Phase 2 (Trial A NB-A): Suite 3 (Trial A NB-A tests) + Suite 5 (Trial A NB-A regression).
Phase 2 (Trial A NB-B): Suite 3 (Trial A NB-B tests) + Suite 5 (Trial A NB-B regression).
Phase 3 (Trial B): Same structure.
Phase 4: Suite 4 must fully pass.

Do not sign off PASS if any test in the applicable suites failed, even if it seems minor.
A shape mismatch that "still runs" is a bug — it means the model is not doing what the
architecture specifies.
