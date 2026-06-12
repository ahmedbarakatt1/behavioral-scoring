"""
Probe: does the deployed model collapse to the heuristic neutral centroid?

Feeds three synthetic 8-frame inputs (constant gray, random noise, all black)
through the same _run_inference + _generate_summary path the FastAPI service
uses, and prints the 8-field behavioral output for each.

If all three rows look essentially the same and cluster around the EMOTION_MAP
'neutral' row, the output-collapse hypothesis is confirmed.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi_service.main import _run_inference, _generate_summary

CASES = {
    "constant_gray_0.5": np.full((8, 3, 224, 224), 0.5, dtype=np.float32),
    "random_uniform":    np.random.default_rng(0).random((8, 3, 224, 224)).astype(np.float32),
    "all_black":         np.zeros((8, 3, 224, 224), dtype=np.float32),
    "all_white":         np.ones((8, 3, 224, 224), dtype=np.float32),
}

print("=" * 78)
print(f"{'input':<22} {'conf':>6} {'anx':>6} {'eng':>6} {'stab':>6} {'comp':>6} "
      f"{'emotion':>9} {'trend':>9}")
print("-" * 78)

results = {}
for name, frames in CASES.items():
    raw = _run_inference(frames)
    results[name] = raw
    print(
        f"{name:<22} "
        f"{raw['confidence_level']:>6.3f} "
        f"{raw['anxiety_signal']:>6.3f} "
        f"{raw['engagement_level']:>6.3f} "
        f"{raw['emotional_stability']:>6.3f} "
        f"{raw['composed_ratio']:>6.3f} "
        f"{raw['dominant_emotion']:>9} "
        f"{raw['engagement_trend']:>9}"
    )

print("=" * 78)
print("\nFull JSON for constant_gray_0.5 (representative):")
gray = results["constant_gray_0.5"]
gray["behavioral_summary"] = _generate_summary(
    confidence=gray["confidence_level"],
    anxiety=gray["anxiety_signal"],
    engagement=gray["engagement_level"],
    trend=gray["engagement_trend"],
)
print(json.dumps(gray, indent=2))

print("\nPairwise L2 distances between the four 4-D regression vectors:")
keys = list(results.keys())
vecs = {
    k: np.array([
        results[k]["confidence_level"],
        results[k]["anxiety_signal"],
        results[k]["engagement_level"],
        results[k]["emotional_stability"],
    ])
    for k in keys
}
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        d = float(np.linalg.norm(vecs[a] - vecs[b]))
        print(f"  {a:<22} <-> {b:<22} = {d:.4f}")
