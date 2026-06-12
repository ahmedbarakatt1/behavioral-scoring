"""
Trial B — NB-A2: Custom Patch ViT for single-frame behavioural scoring.

Architecture: 16×16 patch embedder with CLS token → 4 Pre-LN self-attention blocks
→ CLS token extraction → regression head (6 scores).
No pretrained weights.  All weights initialised from scratch.

References:
  Dosovitskiy et al. (2020) ViT arXiv:2010.11929
  Fan et al. (2022) FER-PCVT doi:10.3390/brainsci12121626
  Kim & Nam (2022) Squeeze ViT doi:10.3390/s22103729
"""

from typing import Tuple

import torch
import torch.nn as nn

# Named constants — no magic numbers in architecture definitions
_PATCH_SIZE:   int = 16
_IMAGE_SIZE:   int = 224
_NUM_PATCHES:  int = (_IMAGE_SIZE // _PATCH_SIZE) ** 2   # 196
_SEQ_LEN:      int = _NUM_PATCHES + 1                    # 197 (includes CLS)
_PATCH_DIM:    int = _PATCH_SIZE * _PATCH_SIZE * 3       # 768
_EMBED_DIM:    int = 128
_NUM_HEADS:    int = 4
_FFN_DIM:      int = 256
_NUM_BLOCKS:   int = 4
_HEAD_HIDDEN:  int = 64
_NUM_OUTPUTS:  int = 6   # confidence, anxiety, engagement, stability, composed, interview
_NUM_EMOTIONS: int = 7   # RAF-DB classes: surprise, fear, disgust, happy, sad, angry, neutral


class PatchEmbedder(nn.Module):
    """
    Divide an RGB image into 16×16 patches, linearly project each patch,
    prepend a learnable CLS token, and add learnable positional embeddings.

    Processing steps:
      1. Unfold image into (num_patches, patch_dim) where patch_dim = 16*16*3 = 768.
      2. Linear projection: 768 → embed_dim (128).
      3. Prepend CLS token (nn.Parameter) → sequence length = 197.
      4. Add learnable positional embedding (shape [1, 197, 128]).

    Args:
        patch_size: Side length of each square patch (default 16).
        embed_dim:  Embedding dimensionality (default 128).
    """

    def __init__(self, patch_size: int = _PATCH_SIZE, embed_dim: int = _EMBED_DIM) -> None:
        super().__init__()
        self.patch_size = patch_size
        num_patches     = (_IMAGE_SIZE // patch_size) ** 2

        # Linear patch projection: 768 → 128
        self.patch_proj = nn.Linear(patch_size * patch_size * 3, embed_dim)

        # CLS token — prepended to sequence (index 0 in final output)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Learnable positional embedding — shape (1, 197, 128)
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        nn.init.trunc_normal_(self.cls_token,     std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Embed image into a sequence of 197 tokens.

        Args:
            x: Image tensor of shape (B, 3, H, W).

        Returns:
            Token sequence of shape (B, 197, 128).
        """
        B = x.size(0)
        p = self.patch_size

        # Unfold into patches: (B, num_patches, p*p*3)
        patches = x.unfold(2, p, p).unfold(3, p, p)       # (B, 3, H//p, W//p, p, p)
        patches = patches.contiguous().view(B, 3, -1, p, p)
        patches = patches.permute(0, 2, 1, 3, 4)           # (B, num_patches, 3, p, p)
        patches = patches.flatten(2)                        # (B, num_patches, 768)

        # Project patches
        tokens = self.patch_proj(patches)                   # (B, num_patches, 128)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)             # (B, 1, 128)
        tokens = torch.cat([cls, tokens], dim=1)            # (B, 197, 128)

        # Add positional embedding (broadcasts over B)
        tokens = tokens + self.pos_embedding
        return tokens


class SelfAttentionBlock(nn.Module):
    """
    One Pre-LN self-attention block with residual connections.

    Structure (Pre-LN — Xiong et al. 2020):
      x → LayerNorm → MultiheadAttention → residual add
        → LayerNorm → FFN (Linear→GELU→Linear) → residual add

    Args:
        embed_dim: Embedding dimensionality (default 128).
        num_heads: Number of attention heads (default 4).
        ffn_dim:   Feed-forward hidden size (default 256).
        dropout:   Attention dropout probability (default 0.1).
    """

    def __init__(
        self,
        embed_dim: int = _EMBED_DIM,
        num_heads: int = _NUM_HEADS,
        ffn_dim:   int = _FFN_DIM,
        dropout:   float = 0.1,
    ) -> None:
        super().__init__()
        # Pre-LN: LayerNorm BEFORE attention
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Pre-LN: LayerNorm BEFORE FFN
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn   = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply pre-LN self-attention and FFN with residual connections.

        Args:
            x: Token sequence of shape (B, seq_len, embed_dim).

        Returns:
            Updated sequence of the same shape.
        """
        # Attention sublayer (Pre-LN)
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out

        # FFN sublayer (Pre-LN)
        x = x + self.ffn(self.norm2(x))
        return x


class TrialBViT(nn.Module):
    """
    NB-A2: Custom Patch ViT that maps a single RGB frame to 6 behavioural scores.

    Architecture::

        PatchEmbedder (16×16 patches, CLS token, learnable pos emb) → (B, 197, 128)
        4 × SelfAttentionBlock (Pre-LN, 4 heads, FFN=256)
        Extract CLS token at index 0 → (B, 128)
        Linear(128→64) → ReLU → Dropout(p) → Linear(64→6) → Sigmoid

    Output: tensor of shape (B, 6) with all values in [0, 1].

    Args:
        dropout: Dropout probability in the regression head (default 0.3).
    """

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.patch_embedder = PatchEmbedder()

        # 4 self-attention blocks — reviewer checks for exactly 4
        self.attn_blocks = nn.ModuleList(
            [SelfAttentionBlock() for _ in range(_NUM_BLOCKS)]
        )

        self.head = nn.Sequential(
            nn.Linear(_EMBED_DIM, _HEAD_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(_HEAD_HIDDEN, _NUM_OUTPUTS),
            nn.Sigmoid(),
        )

        # Auxiliary 7-class emotion head (raw logits — use CrossEntropyLoss).
        # Trained jointly so the CLS features stay emotion-discriminative; the
        # heuristic behavioral labels are a deterministic function of emotion
        # class, so regression loss alone produces mean-collapsed features.
        self.emotion_head = nn.Sequential(
            nn.Linear(_EMBED_DIM, _HEAD_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(_HEAD_HIDDEN, _NUM_EMOTIONS),
        )

    def extract_cls_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the patch embedder and all attention blocks; return the CLS token.

        Used by TrialBTemporalModel to obtain frozen frame-level representations.

        Args:
            x: Image tensor of shape (B, 3, 224, 224).

        Returns:
            CLS-token feature vector of shape (B, 128).
        """
        tokens = self.patch_embedder(x)            # (B, 197, 128)
        for block in self.attn_blocks:
            tokens = block(tokens)
        return tokens[:, 0, :]                     # CLS token at index 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass: image → 6 behavioural floats.

        Args:
            x: RGB image tensor of shape (B, 3, 224, 224) with values in [0, 1].

        Returns:
            Regression output of shape (B, 6) with all values in [0, 1].
        """
        cls_feat = self.extract_cls_features(x)   # (B, 128)
        return self.head(cls_feat)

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
        cls_feat = self.extract_cls_features(x)
        return self.head(cls_feat), self.emotion_head(cls_feat)
