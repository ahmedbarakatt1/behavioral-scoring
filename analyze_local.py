"""
Local interview-video analyzer.

Splits a video into fixed-length segments, runs the deployed NB-A + NB-B
pipeline on each segment, and prints a per-segment behavioral score table
plus a video-level trend derived from the engagement trajectory.

Two fixes over raw inference:
  1. Face detection and cropping per frame (Haar cascade, OpenCV preprocessing)
     closes the distribution gap between RAF-DB face-crop training images and
     full-frame interview video.
  2. Video-level engagement trend is computed from the slope of per-segment
     engagement_level values (linear regression) rather than the NB-B trend
     head, which was trained on 2-3s acted clips and outputs "flat" on OOD input.

Usage:
    python analyze_local.py <video_path> [--chunk-sec 15] [--frames 8]

Examples:
    python analyze_local.py interview.mp4
    python analyze_local.py interview.mp4 --chunk-sec 30
    python analyze_local.py interview.mp4 --chunk-sec 10 --frames 16

IMPORTANT CAVEAT:
  Scores are heuristic-estimated values derived from acted-expression training
  data (RAF-DB + CREMA-D). They reflect the model's mapping of observed pixel
  patterns to an 8-row emotion table, not ground-truth behavioral measurements.
  Use for indicative / research purposes only.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi_service.main import (
    _detect_and_crop_face,
    _device,
    _generate_summary,
    _run_inference,
    _selected_trial,
)

_TRANSFORM = T.Compose([T.ToPILImage(), T.Resize((224, 224)), T.ToTensor()])


# ---------------------------------------------------------------------------
# Frame extraction with face detection
# ---------------------------------------------------------------------------

def extract_segment_frames(
    cap: cv2.VideoCapture,
    start_frame: int,
    end_frame: int,
    num_frames: int,
) -> Tuple[np.ndarray, int]:
    """
    Extract ``num_frames`` uniformly spaced frames from [start_frame, end_frame),
    cropping each to the detected face region before resizing.

    Args:
        cap:         Open cv2.VideoCapture.
        start_frame: First frame index of the segment (inclusive).
        end_frame:   Last frame index of the segment (exclusive).
        num_frames:  Number of frames to sample.

    Returns:
        Tuple of:
          - Float32 array (num_frames, 3, 224, 224) with values in [0, 1].
          - Count of frames where a face was detected.
    """
    end_clamped = max(end_frame - 1, start_frame)
    indices = np.linspace(start_frame, end_clamped, num_frames, dtype=int)
    frames: List[np.ndarray] = []
    n_detected = 0

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            frame_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cropped = _detect_and_crop_face(frame_rgb)
            if cropped is not frame_rgb:   # face was found and cropped
                n_detected += 1
                frame_rgb = cropped

        tensor = _TRANSFORM(frame_rgb)
        frames.append(tensor.numpy())

    return np.stack(frames, axis=0).astype(np.float32), n_detected


# ---------------------------------------------------------------------------
# Video-level trend from engagement trajectory
# ---------------------------------------------------------------------------

def compute_video_trend(engagement_values: List[float]) -> Tuple[str, float]:
    """
    Derive engagement trend from the slope of a linear fit over all segments.

    Args:
        engagement_values: Per-segment engagement_level scores.

    Returns:
        Tuple (trend_string, slope_per_segment) where trend_string is one of
        "rising", "flat", or "declining".
    """
    if len(engagement_values) < 3:
        return "flat", 0.0

    x = np.arange(len(engagement_values), dtype=float)
    slope = float(np.polyfit(x, engagement_values, 1)[0])
    total_change = slope * (len(engagement_values) - 1)

    if total_change > 0.05:
        return "rising", slope
    if total_change < -0.05:
        return "declining", slope
    return "flat", slope


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def _avg_scores(rows: List[Dict]) -> Dict:
    numeric = ["confidence_level", "anxiety_signal", "engagement_level",
               "emotional_stability", "composed_ratio"]
    avg = {k: float(np.mean([r[k] for r in rows])) for k in numeric}

    from collections import Counter
    avg["dominant_emotion"] = Counter(
        r["dominant_emotion"] for r in rows
    ).most_common(1)[0][0]
    # engagement_trend is overridden below by compute_video_trend
    avg["engagement_trend"] = Counter(
        r["engagement_trend"] for r in rows
    ).most_common(1)[0][0]
    return avg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze behavioral scores in a local interview video"
    )
    parser.add_argument("video", type=Path, help="Path to the video file")
    parser.add_argument(
        "--chunk-sec", type=float, default=15.0,
        help="Segment length in seconds (default: 15)"
    )
    parser.add_argument(
        "--frames", type=int, default=8,
        help="Frames sampled per segment (default: 8)"
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"ERROR: video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: cannot open video: {video_path}", file=sys.stderr)
        sys.exit(1)

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s   = total_frames / fps
    chunk_frames = int(args.chunk_sec * fps)

    segments: List[Tuple[int, int]] = []
    start = 0
    while start < total_frames:
        end = min(start + chunk_frames, total_frames)
        if end - start >= int(fps):
            segments.append((start, end))
        start = end

    print(f"\nAnalyzing : {video_path.name}")
    print(f"Duration  : {_fmt_time(duration_s)}  |  "
          f"Total frames: {total_frames}  |  FPS: {fps:.1f}")
    print(f"Segments  : {len(segments)} x {args.chunk_sec:.0f}s  |  "
          f"{args.frames} frames each  |  face-crop enabled")
    print(f"Model     : Trial {_selected_trial.upper()} (deployed checkpoint)\n")
    print("CAVEAT: scores are heuristic proxy values, not ground-truth measurements.\n")

    hdr = (f"{'Seg':>3}  {'Time':>11}  "
           f"{'Conf':>5} {'Anx':>5} {'Eng':>5} {'Stab':>5} {'Comp':>5}  "
           f"{'Faces':>5}  {'Emotion':>9}  {'Trend':>9}")
    sep = "-" * len(hdr)
    print(hdr)
    print(sep)

    all_results: List[Dict] = []
    total_face_frames = 0
    total_sampled_frames = 0

    for seg_num, (s_frame, e_frame) in enumerate(segments, start=1):
        t_start  = s_frame / fps
        t_end    = e_frame / fps
        time_str = f"{_fmt_time(t_start)}-{_fmt_time(t_end)}"

        frames_np, n_faces = extract_segment_frames(
            cap, s_frame, e_frame, args.frames
        )
        total_face_frames    += n_faces
        total_sampled_frames += args.frames

        raw = _run_inference(frames_np)
        all_results.append(raw)

        print(
            f"{seg_num:>3}  {time_str:>11}  "
            f"{raw['confidence_level']:>5.3f} "
            f"{raw['anxiety_signal']:>5.3f} "
            f"{raw['engagement_level']:>5.3f} "
            f"{raw['emotional_stability']:>5.3f} "
            f"{raw['composed_ratio']:>5.2f}  "
            f"{n_faces:>4}/{args.frames}  "
            f"{raw['dominant_emotion']:>9}  "
            f"{raw['engagement_trend']:>9}"
        )

    cap.release()

    if not all_results:
        print("No segments processed.")
        return

    avg = _avg_scores(all_results)

    # --- Video-level trend from engagement trajectory (replaces NB-B head) ---
    engagement_series = [r["engagement_level"] for r in all_results]
    video_trend, slope = compute_video_trend(engagement_series)
    avg["engagement_trend"] = video_trend

    print(sep)
    print(
        f"{'AVG':>3}  {'overall':>11}  "
        f"{avg['confidence_level']:>5.3f} "
        f"{avg['anxiety_signal']:>5.3f} "
        f"{avg['engagement_level']:>5.3f} "
        f"{avg['emotional_stability']:>5.3f} "
        f"{avg['composed_ratio']:>5.2f}  "
        f"{total_face_frames:>4}/{total_sampled_frames}  "
        f"{avg['dominant_emotion']:>9}  "
        f"{video_trend:>9}"
    )
    print()

    # --- Per-trait variation ---
    numeric = ["confidence_level", "anxiety_signal", "engagement_level",
               "emotional_stability", "composed_ratio"]
    print("Score variation across segments (std dev):")
    for k in numeric:
        vals = [r[k] for r in all_results]
        print(f"  {k:<22}  mean={np.mean(vals):.3f}  std={np.std(vals):.3f}  "
              f"range=[{min(vals):.3f}, {max(vals):.3f}]")

    face_pct = 100 * total_face_frames / total_sampled_frames if total_sampled_frames else 0
    print(f"\nFace detection rate : {total_face_frames}/{total_sampled_frames} "
          f"frames ({face_pct:.0f}%)")
    print(f"Video-level trend   : {video_trend}  "
          f"(engagement slope = {slope:+.4f}/segment)")

    # --- Plain-English summary ---
    summary = _generate_summary(
        confidence=avg["confidence_level"],
        anxiety=avg["anxiety_signal"],
        engagement=avg["engagement_level"],
        trend=video_trend,
    )
    print(f"\nOverall summary:\n  {summary}\n")


if __name__ == "__main__":
    main()
