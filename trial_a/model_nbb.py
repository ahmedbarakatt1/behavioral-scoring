"""
Trial A — NB-B1: Frozen TrialACNN backbone + 2-layer Pre-LN Transformer
for temporal behavioural scoring across 8-frame clips.

Architecture: frozen NB-A1 feature extractor → linear projection →
learnable positional embeddings → Pre-LN TransformerEncoder →
mean pool → regression head (5 scores) + trend classification head (3 classes).

No pretrained weights.  Backbone frozen at initialisation.
Pre-extraction workflow: see trial_a/train_nbb.py.

References:
  Vaswani et al. (2017) Attention Is All You Need, NeurIPS.
  Xiong et al. (2020) On Layer Normalisation in Transformer, ICML.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from trial_a.model_nba import TrialACNN

# Named constants
_BACKBONE_DIM: int = 128    # TrialACNN feature vector size
_PROJ_DIM: int = 256        # Transformer d_model
_NUM_FRAMES: int = 8        # fixed temporal sequence length
_NHEAD: int = 4
_DIM_FEEDFORWARD: int = 512
_NUM_LAYERS: int = 2
_REG_OUTPUTS: int = 5       # confidence, anxiety, engagement, stability, composed
_TREND_CLASSES: int = 3     # 0=rising, 1=flat, 2=declining


class TrialATemporalModel(nn.Module):
    """
    NB-B1: Temporal model built on a frozen TrialACNN backbone with a
    2-layer Pre-LN Transformer aggregating 8 frame-level features.

    Architecture::

        Input (B, 8, 3, 224, 224) ─ OR ─ pre-extracted (B, 8, 128)
          ↓  [frozen backbone when full video input]
        Frame features  (B, 8, 128)
          ↓  Linear(128 → 256)
        Projected       (B, 8, 256)
          ↓  + nn.Embedding(8, 256) learnable positional encoding
          ↓  Pre-LN TransformerEncoder (2 layers, 4 heads, FFN=512)
          ↓  mean over sequence dimension
        Pooled          (B, 256)
          ├─ Linear(256→128)→ReLU→Dropout→Linear(128→5)→Sigmoid  →  (B, 5) regression
          └─ Linear(256→64)→ReLU→Linear(64→3)                    →  (B, 3) trend logits

    The regression head predicts 5 behavioural floats; the trend head outputs
    logits (no Sigmoid/Softmax — use CrossEntropyLoss during training).

    Args:
        backbone_path: Optional path to a saved TrialACNN checkpoint.
                       If ``None``, backbone weights are random (still frozen).
        dropout:       Dropout probability in the regression head (default 0.2).
    """

    def __init__(
        self,
        backbone_path: Optional[Union[Path, str]] = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        # ── Frozen backbone ──────────────────────────────────────────────────
        self.backbone = TrialACNN()
        if backbone_path is not None:
            state = torch.load(Path(backbone_path), map_location="cpu")
            self.backbone.load_state_dict(state)

        # Freeze ALL backbone parameters — verified by reviewer
        for param in self.backbone.parameters():
            param.requires_grad = False

        # ── Temporal processing ──────────────────────────────────────────────
        self.project = nn.Linear(_BACKBONE_DIM, _PROJ_DIM)

        # Learnable positional encoding — NOT sinusoidal (per CLAUDE.md)
        self.pos_encoding = nn.Embedding(_NUM_FRAMES, _PROJ_DIM)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=_PROJ_DIM,
            nhead=_NHEAD,
            dim_feedforward=_DIM_FEEDFORWARD,
            norm_first=True,        # Pre-LN — Xiong et al. (2020) REQUIRED
            batch_first=True,       # (B, T, D) layout
            dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=_NUM_LAYERS)

        # ── Heads ────────────────────────────────────────────────────────────
        self.regression_head = nn.Sequential(
            nn.Linear(_PROJ_DIM, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, _REG_OUTPUTS),
            nn.Sigmoid(),           # clamp output to [0, 1]
        )
        # Trend head: raw logits — Sigmoid/Softmax must NOT be applied here
        self.trend_head = nn.Sequential(
            nn.Linear(_PROJ_DIM, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, _TREND_CLASSES),
        )

    def _encode_frames(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract per-frame features from a full video tensor using frozen backbone.

        Args:
            x: Video tensor of shape (B, T, C, H, W).

        Returns:
            Feature tensor of shape (B, T, 128).
        """
        B, T, C, H, W = x.shape
        frames = x.view(B * T, C, H, W)
        feats = self.backbone.extract_features(frames)   # (B*T, 128)
        return feats.view(B, T, _BACKBONE_DIM)

    def forward_from_features(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the transformer and heads on pre-extracted frame features.

        Used in the training loop to avoid re-running the frozen backbone
        each epoch (see train_nbb.py pre-extraction workflow).

        Args:
            feats: Pre-extracted feature tensor of shape (B, T, 128).

        Returns:
            Tuple (reg_out, trend_out):
              - reg_out   shape (B, 5) with values in [0, 1]
              - trend_out shape (B, 3) logits
        """
        B, T, _ = feats.shape
        projected = self.project(feats)                              # (B, T, 256)
        positions = torch.arange(T, device=feats.device)
        projected = projected + self.pos_encoding(positions)        # broadcast over B
        encoded   = self.transformer(projected)                     # (B, T, 256)
        pooled    = encoded.mean(dim=1)                             # (B, 256)
        return self.regression_head(pooled), self.trend_head(pooled)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass accepting either full video or pre-extracted features.

        Shapes accepted:
          - (B, T, C, H, W) — full video; backbone runs internally (frozen)
          - (B, T, 128)     — pre-extracted frame features; backbone skipped

        Args:
            x: Input tensor (see shapes above).

        Returns:
            Tuple (reg_out, trend_out):
              - reg_out   shape (B, 5) with values in [0, 1]
              - trend_out shape (B, 3) logits (use CrossEntropyLoss, not BCELoss)

        Raises:
            ValueError: If input dimensionality is not 3 (features) or 5 (video).
        """
        if x.ndim == 5:
            feats = self._encode_frames(x)
        elif x.ndim == 3:
            feats = x
        else:
            raise ValueError(
                f"Expected 3-D (B,T,128) or 5-D (B,T,C,H,W) input, got shape {x.shape}"
            )
        return self.forward_from_features(feats)
