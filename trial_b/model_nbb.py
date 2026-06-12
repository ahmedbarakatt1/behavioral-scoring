"""
Trial B — NB-B2: Frozen TrialBViT backbone + Bidirectional LSTM for temporal
behavioural scoring across 8-frame clips.

Architecture: frozen NB-A2 CLS-feature extractor → Bi-LSTM (2 layers, hidden=128)
→ concat of final forward + backward hidden states (256-dim) →
regression head (5 scores) + trend classification head (3 classes).

No pretrained weights.  Backbone frozen at initialisation.
Pre-extraction workflow: see trial_b/train_nbb.py.

References:
  Schuster & Paliwal (1997) Bidirectional RNNs, IEEE Trans. Signal Processing.
  Zhao & Chen (2021) BiLSTM for emotion doi:10.1155/2021/9967592.
  Fan et al. (2022) FER-PCVT doi:10.3390/brainsci12121626.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from trial_b.model_nba import TrialBViT

# Named constants
_BACKBONE_DIM: int = 128    # TrialBViT CLS-token feature size
_LSTM_HIDDEN:  int = 128    # per-direction LSTM hidden size
_LSTM_LAYERS:  int = 2
_POOL_DIM:     int = _LSTM_HIDDEN * 2   # 256 — concat forward + backward finals
_REG_OUTPUTS:  int = 5      # confidence, anxiety, engagement, stability, composed
_TREND_CLASSES: int = 3     # 0=rising, 1=flat, 2=declining


class TrialBTemporalModel(nn.Module):
    """
    NB-B2: Temporal model built on a frozen TrialBViT backbone with a
    2-layer Bidirectional LSTM aggregating 8 CLS-token features.

    Architecture::

        Input (B, 8, 3, 224, 224) ─ OR ─ pre-extracted (B, 8, 128)
          ↓  [frozen backbone when full video input]
        CLS features (B, 8, 128)
          ↓  Bi-LSTM (num_layers=2, hidden=128, bidirectional=True, dropout=0.2)
          ↓  Concatenate final forward hidden + final backward hidden
        Pooled (B, 256)
          ├─ Linear(256→128)→ReLU→Dropout→Linear(128→5)→Sigmoid  →  (B, 5) regression
          └─ Linear(256→64)→ReLU→Linear(64→3)                    →  (B, 3) trend logits

    The regression head predicts 5 behavioural floats; the trend head outputs
    logits (no Sigmoid/Softmax — use CrossEntropyLoss during training).

    The final representation is the CONCATENATION of the last forward hidden
    state (from the last time step) and the last backward hidden state (from
    the first time step), both from the top LSTM layer — yielding a 256-dim
    vector.  This is NOT simply the last time step's output.

    Args:
        backbone_path: Optional path to a saved TrialBViT checkpoint.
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
        self.backbone = TrialBViT()
        if backbone_path is not None:
            state = torch.load(Path(backbone_path), map_location="cpu")
            self.backbone.load_state_dict(state)

        # Freeze ALL backbone parameters — verified by reviewer
        for param in self.backbone.parameters():
            param.requires_grad = False

        # ── Temporal processing — Bidirectional LSTM ─────────────────────────
        # input_size = 128 (CLS feature dim)
        # hidden_size = 128 per direction → concat gives 256
        # num_layers = 2 — reviewer check
        # bidirectional = True — reviewer check
        self.bilstm = nn.LSTM(
            input_size=_BACKBONE_DIM,
            hidden_size=_LSTM_HIDDEN,
            num_layers=_LSTM_LAYERS,
            bidirectional=True,
            batch_first=True,
            dropout=0.2,         # inter-layer dropout (only applies when num_layers > 1)
        )

        # ── Heads ────────────────────────────────────────────────────────────
        self.regression_head = nn.Sequential(
            nn.Linear(_POOL_DIM, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, _REG_OUTPUTS),
            nn.Sigmoid(),
        )
        # Trend head: raw logits — Sigmoid/Softmax must NOT be applied here
        self.trend_head = nn.Sequential(
            nn.Linear(_POOL_DIM, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, _TREND_CLASSES),
        )

    def _encode_frames(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract per-frame CLS features from a full video tensor via frozen backbone.

        Args:
            x: Video tensor of shape (B, T, C, H, W).

        Returns:
            CLS feature tensor of shape (B, T, 128).
        """
        B, T, C, H, W = x.shape
        frames = x.view(B * T, C, H, W)
        feats  = self.backbone.extract_cls_features(frames)   # (B*T, 128)
        return feats.view(B, T, _BACKBONE_DIM)

    def _pool_bilstm(self, feats: torch.Tensor) -> torch.Tensor:
        """
        Run Bi-LSTM and pool by concatenating final forward + backward hidden states.

        The final REPRESENTATION is:
          concat(h_forward[-1, last_time_step], h_backward[-1, first_time_step])
        where [-1] refers to the top LSTM layer.

        This is different from simply taking lstm_out[:, -1, :] (which would only
        use the forward hidden at the last step — not the backward).

        Args:
            feats: Frame-feature tensor of shape (B, T, 128).

        Returns:
            Pooled representation of shape (B, 256).
        """
        _, (h_n, _) = self.bilstm(feats)
        # h_n shape: (num_layers * 2, B, hidden_size) — interleaved forward/backward
        # Top layer: forward = h_n[-2], backward = h_n[-1]
        h_forward  = h_n[-2]   # (B, 128) — top layer, forward direction
        h_backward = h_n[-1]   # (B, 128) — top layer, backward direction
        return torch.cat([h_forward, h_backward], dim=1)   # (B, 256)

    def forward_from_features(self, feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run Bi-LSTM and heads on pre-extracted frame features.

        Used in the training loop to avoid re-running the frozen backbone.

        Args:
            feats: Pre-extracted feature tensor of shape (B, T, 128).

        Returns:
            Tuple (reg_out, trend_out):
              - reg_out   shape (B, 5) with values in [0, 1]
              - trend_out shape (B, 3) logits
        """
        pooled = self._pool_bilstm(feats)
        return self.regression_head(pooled), self.trend_head(pooled)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass accepting either full video or pre-extracted features.

        Shapes accepted:
          - (B, T, C, H, W) — full video; backbone runs internally (frozen)
          - (B, T, 128)     — pre-extracted CLS features; backbone skipped

        Args:
            x: Input tensor (see shapes above).

        Returns:
            Tuple (reg_out, trend_out):
              - reg_out   shape (B, 5) with values in [0, 1]
              - trend_out shape (B, 3) logits (use CrossEntropyLoss)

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
