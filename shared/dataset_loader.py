"""
Dataset loaders for EraMatch Behavioral AI.

Provides PyTorch Dataset classes for:
  - RAF-DB  (single-frame, training for NB-A1 / NB-A2)
  - FER2013 (single-frame, FOR GENERALIZATION TEST ONLY — never train)
  - CREMA-D (video clips, training for NB-B1 / NB-B2)
  - RAVDESS (video clips, optional training for NB-B1 / NB-B2)

All video loaders convert .flv → .mp4 via ffmpeg before reading with OpenCV.
Frames are extracted uniformly (linspace indices) — never first-N or random.
Actor-aware splitting (80/10/10 by unique actor ID) is enforced.

References:
  Li & Deng (2017) RAF-DB, CVPR.
  Goodfellow et al. (2013) FER2013, ICML Workshop.
  Cao et al. (2014) CREMA-D, IEEE TAFFC.
  Livingstone & Russo (2018) RAVDESS, PLoS ONE.
  Gómez-Zaragozá et al. (2024) EMOVOME, arXiv:2403.02167.
"""

import logging
import random
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

from shared.heuristic_map import get_behavioral_scores, get_trend_label

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# RAF-DB folder number (string) → emotion name
# Mapping: 1=Surprise, 2=Fear, 3=Disgust, 4=Happy, 5=Sad, 6=Angry, 7=Neutral
RAFDB_FOLDER_TO_EMOTION: Dict[str, str] = {
    "1": "surprise",
    "2": "fear",
    "3": "disgust",
    "4": "happy",
    "5": "sad",
    "6": "angry",
    "7": "neutral",
}

# Canonical 7-class emotion ordering (RAF-DB folder order) used by the
# auxiliary classification head in NB-A training and at inference.
EMOTION_CLASSES: List[str] = [
    "surprise", "fear", "disgust", "happy", "sad", "angry", "neutral"
]
EMOTION_TO_INDEX: Dict[str, int] = {e: i for i, e in enumerate(EMOTION_CLASSES)}

# CREMA-D emotion codes embedded in filenames
CREMAD_EMOTION_CODE: Dict[str, str] = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

# RAVDESS EE field → emotion name
# RAVDESS labels 01-08; 06="fearful"→"fear", 08="surprised"→"surprise"
RAVDESS_EMOTION_CODE: Dict[str, str] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}

# Ordered trait lists used to build label tensors
TRAITS_6: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed", "interview"
]
TRAITS_5: List[str] = [
    "confidence", "anxiety", "engagement", "stability", "composed"
]

NUM_FRAMES: int = 8
IMAGE_SIZE: Tuple[int, int] = (224, 224)

# Default transform: resize + scale pixels to [0, 1] (used for validation and inference)
_DEFAULT_IMAGE_TRANSFORM: T.Compose = T.Compose([
    T.Resize(IMAGE_SIZE),
    T.ToTensor(),  # uint8 → float32 in [0.0, 1.0]
])

# Strong augmentation transform for training only.
# Designed to close the gap between RAF-DB acted face crops and naturalistic
# video frames: scale/position jitter, lighting variation, partial occlusion.
_TRAIN_IMAGE_TRANSFORM: T.Compose = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE[0], scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
    T.RandomGrayscale(p=0.15),
    T.ToTensor(),
    T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])

# Supported image extensions for RAF-DB
_IMAGE_EXTENSIONS: frozenset = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


# ---------------------------------------------------------------------------
# Filename parsers (public so tests can call them directly)
# ---------------------------------------------------------------------------

def parse_cremad_filename(filename: str) -> Tuple[str, str, str]:
    """
    Parse a CREMA-D filename into (actor_id, emotion, intensity).

    Format: ``{ActorID}_{Sentence}_{Emotion}_{Level}.flv``
    Example: ``1001_IEO_ANG_HI.flv`` → ("1001", "angry", "HI")

    Args:
        filename: Basename of the CREMA-D file (with or without path).

    Returns:
        Tuple of (actor_id, emotion_name, intensity_code).

    Raises:
        ValueError: If the filename does not match the expected format or
                    contains an unrecognised emotion code.
    """
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(
            f"CREMA-D filename must have ≥4 underscore-separated segments, "
            f"got: '{filename}'"
        )

    actor_id = parts[0]
    emotion_code = parts[2]
    intensity = parts[3]

    if emotion_code not in CREMAD_EMOTION_CODE:
        raise ValueError(
            f"Unrecognised CREMA-D emotion code '{emotion_code}' in '{filename}'. "
            f"Valid codes: {sorted(CREMAD_EMOTION_CODE.keys())}"
        )

    return actor_id, CREMAD_EMOTION_CODE[emotion_code], intensity


def parse_ravdess_filename(filename: str) -> Tuple[str, str, str]:
    """
    Parse a RAVDESS filename into (actor_id, emotion, intensity).

    Format: ``MM-CC-EE-II-SS-RR-AA.mp4``
    Fields: MM=modality, CC=channel, EE=emotion, II=intensity,
            SS=statement, RR=repetition, AA=actor (01-24).
    Example: ``02-01-06-01-02-01-12.mp4`` → ("12", "fear", "01")

    Args:
        filename: Basename of the RAVDESS file (with or without path).

    Returns:
        Tuple of (actor_id, emotion_name, intensity_code).

    Raises:
        ValueError: If the filename does not match the expected format or
                    contains an unrecognised emotion code.
    """
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) != 7:
        raise ValueError(
            f"RAVDESS filename must have exactly 7 dash-separated fields, "
            f"got {len(parts)} in: '{filename}'"
        )

    emotion_code = parts[2]   # EE
    intensity = parts[3]      # II — maps directly to INTENSITY_SCALE key "01" or "02"
    actor_id = parts[6]       # AA — last field

    if emotion_code not in RAVDESS_EMOTION_CODE:
        raise ValueError(
            f"Unrecognised RAVDESS emotion code '{emotion_code}' in '{filename}'. "
            f"Valid codes: {sorted(RAVDESS_EMOTION_CODE.keys())}"
        )

    return actor_id, RAVDESS_EMOTION_CODE[emotion_code], intensity


# ---------------------------------------------------------------------------
# Video helpers
# ---------------------------------------------------------------------------

def convert_flv_to_mp4(flv_path: Path, cache_dir: Optional[Path] = None) -> Path:
    """
    Convert a CREMA-D ``.flv`` file to ``.mp4`` using ffmpeg.

    OpenCV's FLV support is unreliable; converting to H.264 MP4 first avoids
    silent frame-extraction failures.  The converted file is cached so
    subsequent calls are instant.

    Args:
        flv_path:  Path to the source ``.flv`` file.
        cache_dir: Directory for the converted file.  Defaults to the same
                   directory as ``flv_path``.

    Returns:
        Path to the ``.mp4`` file.

    Raises:
        FileNotFoundError:          If ``flv_path`` does not exist.
        subprocess.CalledProcessError: If ffmpeg exits with a non-zero code.
    """
    flv_path = Path(flv_path)
    if not flv_path.exists():
        raise FileNotFoundError(f"FLV file not found: {flv_path}")

    out_dir = Path(cache_dir) if cache_dir else flv_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / (flv_path.stem + ".mp4")

    if mp4_path.exists():
        return mp4_path

    cmd: List[str] = [
        "ffmpeg", "-i", str(flv_path),
        "-c:v", "libx264", "-crf", "23",
        "-c:a", "aac",
        "-y", str(mp4_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode, cmd, result.stdout, result.stderr
        )
    logger.debug("Converted %s → %s", flv_path.name, mp4_path.name)
    return mp4_path


def extract_frames(
    video_path: Path,
    num_frames: int = NUM_FRAMES,
    crop_face: bool = False,
) -> np.ndarray:
    """
    Extract ``num_frames`` uniformly spaced frames from a video using OpenCV.

    Frame indices are chosen with ``np.linspace`` so they span the whole clip
    evenly.  If a frame read fails, the previous valid frame is repeated.

    Args:
        video_path: Path to the video file (.mp4 or similar).
        num_frames: Number of frames to extract (default: 8).
        crop_face:  When True, each frame is cropped to the detected face
                    region (Haar cascade) before resizing — matches the
                    RAF-DB tight-crop domain and the inference pipeline.

    Returns:
        NumPy array of shape ``(num_frames, H, W, 3)`` in RGB uint8 format,
        where H = W = 224.

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        RuntimeError:      If OpenCV cannot open the file or the clip is empty.
    """
    import cv2  # OpenCV — preprocessing only, not a feature extractor

    from shared.face_crop import detect_and_crop_face

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video: {video_path}")

    total: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Video reports zero frames: {video_path}")

    indices: np.ndarray = np.linspace(0, total - 1, num_frames, dtype=int)

    frames: List[np.ndarray] = []
    fallback: Optional[np.ndarray] = None

    for frame_idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            frame = fallback if fallback is not None else np.zeros(
                (*IMAGE_SIZE, 3), dtype=np.uint8
            )
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if crop_face:
                frame = detect_and_crop_face(frame)
            frame = cv2.resize(frame, IMAGE_SIZE)
            fallback = frame

        frames.append(frame)

    cap.release()
    return np.stack(frames)  # (num_frames, H, W, 3)


# ---------------------------------------------------------------------------
# RAF-DB Dataset
# ---------------------------------------------------------------------------

class RAFDBDataset(Dataset):
    """
    PyTorch Dataset for RAF-DB single-frame emotion images.

    Directory layout expected::

        root/
          1/   (Surprise)
          2/   (Fear)
          3/   (Disgust)
          4/   (Happy)
          5/   (Sad)
          6/   (Angry)
          7/   (Neutral)

    Each image is mapped to a 6-float behavioural label vector via the heuristic
    map.  A fixed ``intensity`` ("MD" by default) is applied uniformly because
    RAF-DB does not provide intensity annotations.

    Returns:
        ``(image_tensor [3, 224, 224], label_tensor [6,])``
    """

    def __init__(
        self,
        root: Path,
        intensity: str = "MD",
        transform: Optional[T.Compose] = None,
        return_emotion: bool = False,
    ) -> None:
        """
        Args:
            root:           Path whose immediate children are the numbered
                            subdirectories 1–7.
            intensity:      Intensity code applied to all samples (default "MD").
            transform:      Image transform; defaults to Resize(224) + ToTensor.
            return_emotion: When True, ``__getitem__`` additionally returns the
                            integer emotion class index (EMOTION_CLASSES order)
                            for the auxiliary classification loss.

        Raises:
            ValueError: If ``root`` does not exist.
        """
        self.root = Path(root)
        if not self.root.exists():
            raise ValueError(f"RAF-DB root directory does not exist: {self.root}")

        self.intensity = intensity
        self.return_emotion = return_emotion
        self.transform: T.Compose = transform or _DEFAULT_IMAGE_TRANSFORM
        self.samples: List[Tuple[Path, str]] = []  # (image_path, emotion_name)

        for folder_num, emotion_name in RAFDB_FOLDER_TO_EMOTION.items():
            folder = self.root / folder_num
            if not folder.is_dir():
                logger.warning("RAF-DB subfolder not found, skipping: %s", folder)
                continue
            for img_path in sorted(folder.iterdir()):
                if img_path.suffix.lower() in _IMAGE_EXTENSIONS:
                    self.samples.append((img_path, emotion_name))

        logger.info(
            "RAFDBDataset: %d samples from %s", len(self.samples), self.root
        )

    def __len__(self) -> int:
        """Return the total number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load one sample.

        Returns:
            ``(image_tensor [3, 224, 224], label_tensor [6,])``

        Raises:
            OSError: If the image file cannot be read.
        """
        img_path, emotion = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image_tensor: torch.Tensor = self.transform(image)

        scores = get_behavioral_scores(emotion, self.intensity)
        label = torch.tensor(
            [scores[t] for t in TRAITS_6], dtype=torch.float32
        )
        if self.return_emotion:
            return image_tensor, label, EMOTION_TO_INDEX[emotion]
        return image_tensor, label


# ---------------------------------------------------------------------------
# FER2013 Dataset — FOR GENERALIZATION TEST ONLY
# ---------------------------------------------------------------------------

class FER2013Dataset(Dataset):
    """
    FOR GENERALIZATION TEST ONLY — NOT FOR TRAINING.

    PyTorch Dataset for the FER2013 CSV dataset.

    CSV columns: emotion (int 0–6), pixels (space-separated uint8), Usage.
    Emotion mapping (FER2013): 0=Angry, 1=Disgust, 2=Fear, 3=Happy,
                                4=Sad, 5=Surprise, 6=Neutral.

    Returns:
        ``(image_tensor [3, 224, 224], label_tensor [6,])``
    """

    # FER2013 integer code → our emotion name
    FER_EMOTION_CODE: Dict[int, str] = {
        0: "angry",
        1: "disgust",
        2: "fear",
        3: "happy",
        4: "sad",
        5: "surprise",
        6: "neutral",
    }

    def __init__(
        self,
        csv_path: Path,
        split: str = "PrivateTest",
        intensity: str = "MD",
        transform: Optional[T.Compose] = None,
    ) -> None:
        """
        FOR GENERALIZATION TEST ONLY — NOT FOR TRAINING.

        Args:
            csv_path:  Path to ``fer2013.csv``.
            split:     Dataset partition to load (Training / PrivateTest /
                       PublicTest).  Defaults to "PrivateTest".
            intensity: Intensity code for heuristic labels (default "MD").
            transform: Image transform; defaults to Resize(224) + ToTensor.

        Raises:
            ValueError: If ``csv_path`` does not exist.
            ImportError: If pandas is not installed.
        """
        # FOR GENERALIZATION TEST ONLY — NOT FOR TRAINING.
        import pandas as pd  # optional dependency; fail fast with clear message

        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise ValueError(f"FER2013 CSV not found: {csv_path}")

        self.intensity = intensity
        self.transform: T.Compose = transform or _DEFAULT_IMAGE_TRANSFORM

        df = pd.read_csv(csv_path)
        if "Usage" in df.columns:
            df = df[df["Usage"] == split].reset_index(drop=True)

        self._emotions: np.ndarray = df["emotion"].to_numpy(dtype=np.int32)
        self._pixels: List[str] = df["pixels"].tolist()

        logger.info(
            "FER2013Dataset [%s, TEST-ONLY]: %d samples from %s",
            split, len(self._emotions), csv_path,
        )

    def __len__(self) -> int:
        """Return the number of samples in the chosen split."""
        return len(self._emotions)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load one FER2013 sample.

        Returns:
            ``(image_tensor [3, 224, 224], label_tensor [6,])``
        """
        emotion_int = int(self._emotions[idx])
        emotion = self.FER_EMOTION_CODE[emotion_int]

        pixels = np.array(self._pixels[idx].split(), dtype=np.uint8).reshape(48, 48)
        image = Image.fromarray(pixels, mode="L").convert("RGB")
        image_tensor: torch.Tensor = self.transform(image)

        scores = get_behavioral_scores(emotion, self.intensity)
        label = torch.tensor(
            [scores[t] for t in TRAITS_6], dtype=torch.float32
        )
        return image_tensor, label


# ---------------------------------------------------------------------------
# FER2013 Folder Dataset — FOR GENERALIZATION TEST ONLY
# ---------------------------------------------------------------------------

class FER2013FolderDataset(Dataset):
    """
    FOR GENERALIZATION TEST ONLY — NOT FOR TRAINING.

    Handles the folder-based FER2013 Kaggle layout::

        root/
          train/  (ignored for evaluation)
          test/
            angry/
            disgust/
            fear/
            happy/
            neutral/
            sad/
            surprise/

    Folder names are already our emotion names, so no mapping table is needed.
    "calm" is absent from FER2013 — samples for it simply do not exist.

    Returns:
        ``(image_tensor [3, 224, 224], label_tensor [6,])``
    """

    # FER2013 folder names that map directly to EMOTION_MAP keys
    _FER_FOLDER_EMOTIONS: frozenset = frozenset({
        "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"
    })

    def __init__(
        self,
        root: Path,
        split: str = "test",
        intensity: str = "MD",
        transform: Optional[T.Compose] = None,
    ) -> None:
        """
        FOR GENERALIZATION TEST ONLY — NOT FOR TRAINING.

        Args:
            root:      Path to the FER2013 root whose children are
                       ``train/`` and ``test/`` subdirectories.
            split:     Subdirectory to load — "test" or "train".
                       Defaults to "test" (evaluation only).
            intensity: Intensity code for heuristic labels (default "MD").
            transform: Image transform; defaults to Resize(224) + ToTensor.

        Raises:
            ValueError: If ``root`` or the chosen split directory does not exist.
        """
        # FOR GENERALIZATION TEST ONLY — NOT FOR TRAINING.
        self.root = Path(root)
        split_dir = self.root / split
        if not split_dir.exists():
            raise ValueError(
                f"FER2013 split directory not found: {split_dir}. "
                f"Expected layout: {root}/test/{{angry,disgust,...}}/"
            )

        self.intensity = intensity
        self.transform: T.Compose = transform or _DEFAULT_IMAGE_TRANSFORM
        self.samples: List[Tuple[Path, str]] = []  # (image_path, emotion_name)

        for emotion_dir in sorted(split_dir.iterdir()):
            if not emotion_dir.is_dir():
                continue
            emotion_name = emotion_dir.name.lower()
            if emotion_name not in self._FER_FOLDER_EMOTIONS:
                logger.warning(
                    "FER2013FolderDataset: skipping unrecognised folder '%s'",
                    emotion_dir.name,
                )
                continue
            for img_path in sorted(emotion_dir.iterdir()):
                if img_path.suffix.lower() in _IMAGE_EXTENSIONS:
                    self.samples.append((img_path, emotion_name))

        logger.info(
            "FER2013FolderDataset [%s, TEST-ONLY]: %d samples from %s",
            split, len(self.samples), split_dir,
        )

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load one sample.

        Returns:
            ``(image_tensor [3, 224, 224], label_tensor [6,])``

        Raises:
            OSError: If the image file cannot be read.
        """
        img_path, emotion = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image_tensor: torch.Tensor = self.transform(image)

        scores = get_behavioral_scores(emotion, self.intensity)
        label = torch.tensor(
            [scores[t] for t in TRAITS_6], dtype=torch.float32
        )
        return image_tensor, label


# ---------------------------------------------------------------------------
# CREMA-D Dataset
# ---------------------------------------------------------------------------

class CREMADDataset(Dataset):
    """
    PyTorch Dataset for CREMA-D video clips.

    Filename format: ``{ActorID}_{Sentence}_{Emotion}_{Level}.flv``
    Actor ID is the 4-digit first segment (e.g. ``1001``).

    FLV files are converted to MP4 via ffmpeg on first access; converted files
    are cached in ``cache_dir`` to avoid repeated conversion.

    Returns:
        ``(frames_tensor [8, 3, 224, 224], scores_tensor [5,], trend_label: int)``
    """

    def __init__(
        self,
        root: Path,
        cache_dir: Optional[Path] = None,
        crop_face: bool = True,
    ) -> None:
        """
        Args:
            root:      Directory containing CREMA-D ``.flv`` files.
            cache_dir: Directory for converted ``.mp4`` files.
                       Defaults to ``root``.
            crop_face: Crop each frame to the detected face region (default
                       True) — matches RAF-DB crops and the inference path.

        Raises:
            ValueError: If ``root`` does not exist.
        """
        self.root = Path(root)
        if not self.root.exists():
            raise ValueError(f"CREMA-D root does not exist: {self.root}")

        self.crop_face = crop_face
        self.cache_dir = Path(cache_dir) if cache_dir else self.root
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # (flv_path, actor_id, emotion, intensity)
        self.samples: List[Tuple[Path, str, str, str]] = []

        for flv_path in sorted(self.root.glob("*.flv")):
            try:
                actor_id, emotion, intensity = parse_cremad_filename(flv_path.name)
                self.samples.append((flv_path, actor_id, emotion, intensity))
            except ValueError as exc:
                logger.warning("Skipping unrecognised CREMA-D file %s: %s", flv_path.name, exc)

        logger.info(
            "CREMADDataset: %d clips from %s", len(self.samples), self.root
        )

    def get_actor_sample_pairs(self) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Return ``(actor_id, metadata)`` pairs suitable for ``actor_aware_split``.

        Returns:
            List of ``(actor_id, {"flv_path": str, "emotion": str, "intensity": str})``.
        """
        return [
            (
                actor_id,
                {"flv_path": str(flv_path), "emotion": emotion, "intensity": intensity},
            )
            for flv_path, actor_id, emotion, intensity in self.samples
        ]

    def __len__(self) -> int:
        """Return the number of clips."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Load one clip.

        FLV→MP4 conversion is performed lazily on first access; subsequent
        calls use the cached MP4.

        Returns:
            ``(frames_tensor [8, 3, 224, 224], scores_tensor [5,], trend_label)``
            where ``trend_label`` is 0 (rising), 1 (flat), or 2 (declining).

        Raises:
            FileNotFoundError: If the source FLV file is missing.
            RuntimeError:      If frame extraction fails.
            subprocess.CalledProcessError: If ffmpeg conversion fails.
        """
        flv_path, _, emotion, intensity = self.samples[idx]

        mp4_path = convert_flv_to_mp4(flv_path, self.cache_dir)
        raw_frames = extract_frames(mp4_path, crop_face=self.crop_face)  # (8, 224, 224, 3) uint8

        # Normalise to [0.0, 1.0] and reorder to (8, 3, H, W)
        frames_tensor = torch.from_numpy(raw_frames).float().div_(255.0)
        frames_tensor = frames_tensor.permute(0, 3, 1, 2).contiguous()

        scores = get_behavioral_scores(emotion, intensity)
        label = torch.tensor(
            [scores[t] for t in TRAITS_5], dtype=torch.float32
        )

        trend_label: int = get_trend_label(emotion, intensity)
        return frames_tensor, label, trend_label


# ---------------------------------------------------------------------------
# RAVDESS Dataset
# ---------------------------------------------------------------------------

class RAVDESSDataset(Dataset):
    """
    PyTorch Dataset for RAVDESS video clips.

    Filename format: ``MM-CC-EE-II-SS-RR-AA.mp4``
    Actor ID is the ``AA`` field (last segment, e.g. ``"12"``).

    The dataset directory may organise files under per-actor subdirectories
    (``Actor_01/``, …) or be flat; both layouts are handled via recursive
    ``rglob``.

    Returns:
        ``(frames_tensor [8, 3, 224, 224], scores_tensor [5,], trend_label: int)``
    """

    def __init__(self, root: Path, crop_face: bool = True) -> None:
        """
        Args:
            root:      Path to the RAVDESS root directory.
            crop_face: Crop each frame to the detected face region (default
                       True) — matches RAF-DB crops and the inference path.

        Raises:
            ValueError: If ``root`` does not exist.
        """
        self.root = Path(root)
        if not self.root.exists():
            raise ValueError(f"RAVDESS root does not exist: {self.root}")

        self.crop_face = crop_face

        # (mp4_path, actor_id, emotion, intensity)
        self.samples: List[Tuple[Path, str, str, str]] = []

        for mp4_path in sorted(self.root.rglob("*.mp4")):
            try:
                actor_id, emotion, intensity = parse_ravdess_filename(mp4_path.name)
                self.samples.append((mp4_path, actor_id, emotion, intensity))
            except ValueError as exc:
                logger.warning(
                    "Skipping unrecognised RAVDESS file %s: %s", mp4_path.name, exc
                )

        logger.info(
            "RAVDESSDataset: %d clips from %s", len(self.samples), self.root
        )

    def get_actor_sample_pairs(self) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Return ``(actor_id, metadata)`` pairs suitable for ``actor_aware_split``.

        Returns:
            List of ``(actor_id, {"mp4_path": str, "emotion": str, "intensity": str})``.
        """
        return [
            (
                actor_id,
                {"mp4_path": str(mp4_path), "emotion": emotion, "intensity": intensity},
            )
            for mp4_path, actor_id, emotion, intensity in self.samples
        ]

    def __len__(self) -> int:
        """Return the number of clips."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Load one clip.

        Returns:
            ``(frames_tensor [8, 3, 224, 224], scores_tensor [5,], trend_label)``

        Raises:
            FileNotFoundError: If the MP4 file is missing.
            RuntimeError:      If frame extraction fails.
        """
        mp4_path, _, emotion, intensity = self.samples[idx]

        raw_frames = extract_frames(mp4_path, crop_face=self.crop_face)  # (8, 224, 224, 3) uint8

        frames_tensor = torch.from_numpy(raw_frames).float().div_(255.0)
        frames_tensor = frames_tensor.permute(0, 3, 1, 2).contiguous()

        scores = get_behavioral_scores(emotion, intensity)
        label = torch.tensor(
            [scores[t] for t in TRAITS_5], dtype=torch.float32
        )

        trend_label: int = get_trend_label(emotion, intensity)
        return frames_tensor, label, trend_label


# ---------------------------------------------------------------------------
# Actor-aware split
# ---------------------------------------------------------------------------

def actor_aware_split(
    actor_sample_pairs: List[Tuple[str, Any]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Tuple[str, Any]], List[Tuple[str, Any]], List[Tuple[str, Any]]]:
    """
    Split samples by unique actor ID into train / val / test sets.

    The split is deterministic (controlled by ``seed``) and actor-exclusive:
    no actor ID ever appears in more than one partition.  Clip-level random
    splits are explicitly forbidden per project constraints.

    Args:
        actor_sample_pairs: List of ``(actor_id, sample)`` tuples where
                            ``actor_id`` is a string identifier.
        train_ratio:        Fraction of unique actors for training (default 0.8).
        val_ratio:          Fraction of unique actors for validation (default 0.1).
                            Remaining actors form the test set.
        seed:               Random seed for reproducibility (default 42).

    Returns:
        Tuple ``(train, val, test)`` — each a list of ``(actor_id, sample)``
        tuples from the input.

    Raises:
        ValueError: If ``train_ratio + val_ratio > 1.0``.
        ValueError: If actor overlap is detected between any two partitions
                    (defensive — should never occur with correct logic).
    """
    if train_ratio + val_ratio > 1.0:
        raise ValueError(
            f"train_ratio ({train_ratio}) + val_ratio ({val_ratio}) must be ≤ 1.0"
        )

    unique_actors: List[str] = sorted({pair[0] for pair in actor_sample_pairs})
    rng = random.Random(seed)
    rng.shuffle(unique_actors)

    n = len(unique_actors)
    n_train = round(n * train_ratio)
    n_val = round(n * val_ratio)

    train_actors: frozenset = frozenset(unique_actors[:n_train])
    val_actors:   frozenset = frozenset(unique_actors[n_train : n_train + n_val])
    test_actors:  frozenset = frozenset(unique_actors[n_train + n_val :])

    # Defensive overlap check — should be unreachable
    if train_actors & val_actors:
        raise ValueError("Actor overlap detected between train and val splits")
    if train_actors & test_actors:
        raise ValueError("Actor overlap detected between train and test splits")
    if val_actors & test_actors:
        raise ValueError("Actor overlap detected between val and test splits")

    train = [(a, s) for a, s in actor_sample_pairs if a in train_actors]
    val   = [(a, s) for a, s in actor_sample_pairs if a in val_actors]
    test  = [(a, s) for a, s in actor_sample_pairs if a in test_actors]

    logger.info(
        "Actor-aware split — actors: %d train / %d val / %d test  |  "
        "samples: %d / %d / %d",
        len(train_actors), len(val_actors), len(test_actors),
        len(train), len(val), len(test),
    )

    return train, val, test
