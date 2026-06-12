"""
Trial A — NB-A1: Custom Depthwise Separable CNN for single-frame behavioural scoring.

Architecture: 4-stage depthwise separable CNN → global average pool → regression head.
No pretrained weights.  All weights initialised from scratch.

References:
  Howard et al. (2017) MobileNets arXiv:1704.04861
  Shi et al. (2022) DSA-CNN on RAF-DB doi:10.1117/1.JEI.31.4.043056
"""

from typing import Tuple

import torch
import torch.nn as nn

# Named constants — no magic numbers in architecture definitions
_FEATURE_DIM: int = 128
_HEAD_HIDDEN: int = 64
_NUM_OUTPUTS: int = 6   # confidence, anxiety, engagement, stability, composed, interview
_NUM_EMOTIONS: int = 7  # RAF-DB classes: surprise, fear, disgust, happy, sad, angry, neutral


class DepthwiseSeparableBlock(nn.Module):
    """
    One depthwise-separable convolution stage followed by BN, ReLU, and MaxPool.

    Factorises a standard convolution into:
      1. Depthwise conv  — one filter per input channel (groups=in_channels)
      2. Pointwise conv  — 1×1 conv to mix channels and change depth
      3. BatchNorm → ReLU → MaxPool(2,2)

    Args:
        in_channels:  Number of input feature-map channels.
        out_channels: Number of output feature-map channels.
        kernel_size:  Spatial kernel size for the depthwise conv (default 3).
        padding:      Padding for the depthwise conv to preserve spatial size (default 1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
    ) -> None:
        super().__init__()
        # Depthwise: one filter per channel — groups == in_channels is mandatory
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            padding=padding, groups=in_channels, bias=False,
        )
        # Pointwise: 1×1 conv to project to out_channels
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn    = nn.BatchNorm2d(out_channels)
        self.relu  = nn.ReLU(inplace=True)
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply depthwise → pointwise → BN → ReLU → MaxPool."""
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x


class TrialACNN(nn.Module):
    """
    NB-A1: 4-stage Depthwise Separable CNN that maps a single RGB frame
    to 6 continuous behavioural scores in [0, 1].

    Architecture::

        Stage 1: 3  → 16  ch, DS-block   (224×224 → 112×112)
        Stage 2: 16 → 32  ch, DS-block   (112×112 →  56×56)
        Stage 3: 32 → 64  ch, DS-block   ( 56×56  →  28×28)
        Stage 4: 64 → 128 ch, DS-block   ( 28×28  →  14×14)
        Global Average Pool               → [128]
        Linear(128→64) → ReLU → Dropout(p) → Linear(64→6) → Sigmoid

    Output: tensor of shape (B, 6) with all values in [0, 1].

    Args:
        dropout: Dropout probability in the regression head (default 0.3).
    """

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.stage1 = DepthwiseSeparableBlock(3,   16)
        self.stage2 = DepthwiseSeparableBlock(16,  32)
        self.stage3 = DepthwiseSeparableBlock(32,  64)
        self.stage4 = DepthwiseSeparableBlock(64, 128)
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.head = nn.Sequential(
            nn.Linear(_FEATURE_DIM, _HEAD_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(_HEAD_HIDDEN, _NUM_OUTPUTS),
            nn.Sigmoid(),
        )

        # Auxiliary 7-class emotion head (raw logits — use CrossEntropyLoss).
        # Trained jointly with the regression head so the backbone learns
        # emotion-discriminative features; the heuristic behavioral labels are
        # a deterministic function of emotion class, so MSE/L1 alone produces
        # mean-collapsed, non-discriminative features.
        self.emotion_head = nn.Sequential(
            nn.Linear(_FEATURE_DIM, _HEAD_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(_HEAD_HIDDEN, _NUM_EMOTIONS),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the backbone stages and return the 128-dim feature vector.

        Used by TrialATemporalModel to obtain frozen frame-level representations
        without passing through the regression head.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Feature tensor of shape (B, 128).
        """
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.global_pool(x)
        return x.flatten(1)          # (B, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass: image → 6 behavioural floats.

        Args:
            x: RGB image tensor of shape (B, 3, 224, 224) with values in [0, 1].

        Returns:
            Regression output of shape (B, 6) with all values in [0, 1].
        """
        return self.head(self.extract_features(x))

    def forward_with_emotion(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both behavioural scores and emotion logits.

        Args:
            x: RGB image tensor of shape (B, 3, 224, 224) with values in [0, 1].

        Returns:
            Tuple (scores, emotion_logits):
              - scores         shape (B, 6), values in [0, 1]
              - emotion_logits shape (B, 7), raw logits in EMOTION_CLASSES order
        """
        feats = self.extract_features(x)
        return self.head(feats), self.emotion_head(feats)
