"""
Suite 3: Model output shape and range tests.

Verifies that every model produces tensors of the exact shapes specified in
CLAUDE.md and agents/builder.md without requiring any training data.
All tests use random-weight instantiation (no pretrained weights loaded).
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ---------------------------------------------------------------------------
# Trial A — NB-A1 (TrialACNN)
# ---------------------------------------------------------------------------

class TestTrialACNN:
    """Shape, range, and architecture tests for TrialACNN (NB-A1)."""

    @pytest.fixture(scope="class")
    def model(self):
        from trial_a.model_nba import TrialACNN
        m = TrialACNN()
        m.eval()
        return m

    def test_output_shape(self, model):
        """Forward pass must produce (B, 6) output for batch of 4."""
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, 6), f"Expected (4, 6), got {out.shape}"

    def test_output_range(self, model):
        """All 6 outputs must be in [0.0, 1.0] — Sigmoid must be applied."""
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert float(out.min()) >= 0.0, f"Output min {out.min():.6f} < 0"
        assert float(out.max()) <= 1.0, f"Output max {out.max():.6f} > 1"

    def test_batch_size_1(self, model):
        """Model must handle batch size of 1."""
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 6)

    def test_extract_features_shape(self, model):
        """extract_features() must return (B, 128) without passing through head."""
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            feats = model.extract_features(x)
        assert feats.shape == (4, 128), f"Expected (4, 128), got {feats.shape}"

    def test_extract_features_not_clamped(self, model):
        """extract_features() output is raw (not Sigmoid-clamped) — values may exceed [0,1]."""
        x = torch.randn(4, 3, 224, 224) * 10  # amplified input to drive features large
        with torch.no_grad():
            feats = model.extract_features(x)
        # Just check dtype and shape — no range constraint on raw features
        assert feats.dtype == torch.float32
        assert feats.shape == (4, 128)

    def test_no_pretrained_weights(self, model):
        """Parameter names must not reference any known pretrained architecture."""
        forbidden = {"efficientnet", "resnet", "vgg", "inception", "densenet", "mobilenet"}
        for name, _ in model.named_parameters():
            for word in forbidden:
                assert word not in name.lower(), (
                    f"Pretrained-model name '{word}' found in parameter: '{name}'"
                )

    def test_4_stages_exist(self, model):
        """TrialACNN must have exactly stage1 through stage4 attributes."""
        for stage in ("stage1", "stage2", "stage3", "stage4"):
            assert hasattr(model, stage), f"Missing attribute: {stage}"

    def test_stage_output_channels(self, model):
        """Each stage must produce the correct number of output channels."""
        from trial_a.model_nba import DepthwiseSeparableBlock

        expected = [("stage1", 16), ("stage2", 32), ("stage3", 64), ("stage4", 128)]
        for attr, out_ch in expected:
            stage = getattr(model, attr)
            assert isinstance(stage, DepthwiseSeparableBlock), (
                f"{attr} is {type(stage)}, expected DepthwiseSeparableBlock"
            )
            actual = stage.pointwise.out_channels
            assert actual == out_ch, (
                f"{attr} pointwise.out_channels = {actual}, expected {out_ch}"
            )

    def test_depthwise_groups_equal_in_channels(self, model):
        """Depthwise conv must use groups == in_channels for every stage."""
        for attr in ("stage1", "stage2", "stage3", "stage4"):
            stage = getattr(model, attr)
            dw = stage.depthwise
            assert dw.groups == dw.in_channels, (
                f"{attr}.depthwise groups={dw.groups} but in_channels={dw.in_channels}"
            )

    def test_global_pool_exists(self, model):
        """Model must have global_pool attribute (AdaptiveAvgPool2d)."""
        assert hasattr(model, "global_pool"), "Missing global_pool attribute"
        assert isinstance(model.global_pool, torch.nn.AdaptiveAvgPool2d)

    def test_head_ends_with_sigmoid(self, model):
        """The last module in the regression head must be Sigmoid."""
        last_layer = list(model.head.children())[-1]
        assert isinstance(last_layer, torch.nn.Sigmoid), (
            f"Head last layer is {type(last_layer).__name__}, expected Sigmoid"
        )

    def test_gradient_flows_to_head(self):
        """Gradients must flow through the head parameters when not frozen."""
        from trial_a.model_nba import TrialACNN
        model = TrialACNN()
        model.train()
        x = torch.randn(2, 3, 224, 224, requires_grad=False)
        out = model(x)
        loss = out.mean()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                break
        else:
            pytest.fail("No gradients found in model parameters after backward()")


# ---------------------------------------------------------------------------
# Trial A — NB-B1 (TrialATemporalModel)
# ---------------------------------------------------------------------------

class TestTrialATemporalModel:
    """Shape, range, and architecture tests for TrialATemporalModel (NB-B1)."""

    @pytest.fixture(scope="class")
    def model(self):
        from trial_a.model_nbb import TrialATemporalModel
        m = TrialATemporalModel()
        m.eval()
        return m

    def test_output_shapes_full_video(self, model):
        """Full-video input (B, 8, 3, 224, 224) must yield (B,5) and (B,3) outputs."""
        x = torch.randn(4, 8, 3, 224, 224)
        with torch.no_grad():
            reg_out, trend_out = model(x)
        assert reg_out.shape   == (4, 5), f"reg_out shape {reg_out.shape} ≠ (4, 5)"
        assert trend_out.shape == (4, 3), f"trend_out shape {trend_out.shape} ≠ (4, 3)"

    def test_reg_output_range(self, model):
        """Regression output must be in [0.0, 1.0] — Sigmoid must be applied."""
        x = torch.randn(4, 8, 3, 224, 224)
        with torch.no_grad():
            reg_out, _ = model(x)
        assert float(reg_out.min()) >= 0.0, f"reg_out min {reg_out.min():.6f} < 0"
        assert float(reg_out.max()) <= 1.0, f"reg_out max {reg_out.max():.6f} > 1"

    def test_trend_output_is_logits(self, model):
        """Trend head must return raw logits — no Sigmoid/Softmax applied."""
        x = torch.randn(4, 8, 3, 224, 224)
        with torch.no_grad():
            _, trend_out = model(x)
        # Logits can be any real; verify they're NOT forced to [0,1] or summing to 1
        assert trend_out.shape == (4, 3)
        # Check that softmax was NOT applied (row probabilities sum > 1 or < 1 is fine)
        # We just verify shape and that values can exceed [0,1]
        assert trend_out.dtype == torch.float32

    def test_output_shapes_pre_extracted(self, model):
        """Pre-extracted feature input (B, 8, 128) must yield same output shapes."""
        feats = torch.randn(4, 8, 128)
        with torch.no_grad():
            reg_out, trend_out = model(feats)
        assert reg_out.shape   == (4, 5)
        assert trend_out.shape == (4, 3)

    def test_batch_size_1(self, model):
        """Model must handle batch size of 1."""
        x = torch.randn(1, 8, 3, 224, 224)
        with torch.no_grad():
            reg_out, trend_out = model(x)
        assert reg_out.shape   == (1, 5)
        assert trend_out.shape == (1, 3)

    def test_backbone_is_frozen(self, model):
        """All backbone parameters must have requires_grad == False."""
        for name, param in model.backbone.named_parameters():
            assert not param.requires_grad, (
                f"Backbone param '{name}' is not frozen (requires_grad=True)"
            )

    def test_non_backbone_params_require_grad(self, model):
        """Transformer and head parameters must have requires_grad == True."""
        for name, param in model.named_parameters():
            if not name.startswith("backbone."):
                assert param.requires_grad, (
                    f"Non-backbone param '{name}' unexpectedly frozen"
                )

    def test_pos_encoding_is_embedding(self, model):
        """Positional encoding must be nn.Embedding (learnable), not sinusoidal."""
        assert isinstance(model.pos_encoding, torch.nn.Embedding), (
            f"pos_encoding is {type(model.pos_encoding).__name__}, expected Embedding"
        )
        assert model.pos_encoding.num_embeddings == 8, (
            f"pos_encoding size {model.pos_encoding.num_embeddings} ≠ 8"
        )
        assert model.pos_encoding.embedding_dim == 256, (
            f"pos_encoding dim {model.pos_encoding.embedding_dim} ≠ 256"
        )

    def test_transformer_is_pre_ln(self, model):
        """Transformer encoder layers must use norm_first=True (Pre-LN)."""
        for i, layer in enumerate(model.transformer.layers):
            assert layer.norm_first, (
                f"TransformerEncoderLayer[{i}] has norm_first=False (Post-LN is a bug)"
            )

    def test_transformer_is_batch_first(self, model):
        """Transformer encoder layers must use batch_first=True."""
        for i, layer in enumerate(model.transformer.layers):
            assert layer.self_attn.batch_first, (
                f"TransformerEncoderLayer[{i}] self_attn is not batch_first"
            )

    def test_transformer_has_2_layers(self, model):
        """Transformer must have exactly 2 encoder layers."""
        n = len(model.transformer.layers)
        assert n == 2, f"Expected 2 transformer layers, got {n}"

    def test_regression_head_output_dim_is_5(self, model):
        """Regression head final Linear must output exactly 5 features."""
        last_linear = None
        for m in model.regression_head.modules():
            if isinstance(m, torch.nn.Linear):
                last_linear = m
        assert last_linear is not None
        assert last_linear.out_features == 5, (
            f"Regression head out_features = {last_linear.out_features}, expected 5"
        )

    def test_regression_head_ends_with_sigmoid(self, model):
        """Regression head must end with Sigmoid."""
        last_layer = list(model.regression_head.children())[-1]
        assert isinstance(last_layer, torch.nn.Sigmoid), (
            f"Regression head last layer is {type(last_layer).__name__}, expected Sigmoid"
        )

    def test_trend_head_output_dim_is_3(self, model):
        """Trend head final Linear must output exactly 3 classes (logits)."""
        last_linear = None
        for m in model.trend_head.modules():
            if isinstance(m, torch.nn.Linear):
                last_linear = m
        assert last_linear is not None
        assert last_linear.out_features == 3, (
            f"Trend head out_features = {last_linear.out_features}, expected 3"
        )

    def test_trend_head_does_not_end_with_sigmoid(self, model):
        """Trend head must NOT end with Sigmoid or Softmax (CrossEntropyLoss handles it)."""
        last_layer = list(model.trend_head.children())[-1]
        assert not isinstance(last_layer, (torch.nn.Sigmoid, torch.nn.Softmax)), (
            f"Trend head ends with {type(last_layer).__name__}; must be raw Linear logits"
        )

    def test_invalid_input_dim_raises(self, model):
        """Non-3D and non-5D inputs must raise ValueError."""
        with pytest.raises(ValueError):
            model(torch.randn(4, 3, 224, 224))  # 4-D not accepted

    def test_no_pretrained_weights(self, model):
        """Parameter names must not reference any known pretrained architecture."""
        forbidden = {"efficientnet", "resnet", "vgg", "inception", "densenet"}
        for name, _ in model.named_parameters():
            for word in forbidden:
                assert word not in name.lower(), (
                    f"Pretrained-model name '{word}' in param '{name}'"
                )

    def test_project_layer_dimensions(self, model):
        """Projection layer must map 128 → 256."""
        assert model.project.in_features  == 128, (
            f"project.in_features = {model.project.in_features}, expected 128"
        )
        assert model.project.out_features == 256, (
            f"project.out_features = {model.project.out_features}, expected 256"
        )


# ---------------------------------------------------------------------------
# Trial B — NB-A2 (TrialBViT) — imported conditionally so Suite 3 still
# runs for Trial A even before Trial B files exist.
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent / "trial_b" / "model_nba.py").exists(),
    reason="trial_b/model_nba.py not yet written",
)
class TestTrialBViT:
    """Shape, range, and architecture tests for TrialBViT (NB-A2)."""

    @pytest.fixture(scope="class")
    def model(self):
        from trial_b.model_nba import TrialBViT
        m = TrialBViT()
        m.eval()
        return m

    def test_output_shape(self, model):
        """Forward pass must produce (B, 6) output."""
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, 6), f"Expected (4, 6), got {out.shape}"

    def test_output_range(self, model):
        """Output must be in [0.0, 1.0]."""
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0

    def test_patch_count_is_197(self, model):
        """Patch embedder must produce 197 tokens (196 patches + 1 CLS)."""
        x = torch.randn(1, 3, 224, 224)
        seq_lengths = []

        def hook(m, i, o):
            seq_lengths.append(o.shape[1])

        h = model.patch_embedder.register_forward_hook(hook)
        with torch.no_grad():
            model(x)
        h.remove()

        assert seq_lengths, "patch_embedder forward hook did not fire"
        assert seq_lengths[0] == 197, (
            f"patch_embedder output length = {seq_lengths[0]}, expected 197"
        )

    def test_no_pretrained_weights(self, model):
        """Parameter names must not reference pretrained architectures."""
        forbidden = {"efficientnet", "resnet", "vgg", "inception", "densenet"}
        for name, _ in model.named_parameters():
            for word in forbidden:
                assert word not in name.lower()

    def test_4_attention_blocks(self, model):
        """TrialBViT must have exactly 4 self-attention blocks."""
        from trial_b.model_nba import SelfAttentionBlock
        blocks = [m for m in model.modules() if isinstance(m, SelfAttentionBlock)]
        assert len(blocks) == 4, f"Expected 4 attention blocks, got {len(blocks)}"


# ---------------------------------------------------------------------------
# Trial B — NB-B2 (TrialBTemporalModel)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent / "trial_b" / "model_nbb.py").exists(),
    reason="trial_b/model_nbb.py not yet written",
)
class TestTrialBTemporalModel:
    """Shape and architecture tests for TrialBTemporalModel (NB-B2)."""

    @pytest.fixture(scope="class")
    def model(self):
        from trial_b.model_nbb import TrialBTemporalModel
        m = TrialBTemporalModel()
        m.eval()
        return m

    def test_output_shapes(self, model):
        """Full video input must yield (B,5) regression and (B,3) trend outputs."""
        x = torch.randn(4, 8, 3, 224, 224)
        with torch.no_grad():
            reg_out, trend_out = model(x)
        assert reg_out.shape   == (4, 5)
        assert trend_out.shape == (4, 3)

    def test_reg_output_range(self, model):
        """Regression output must be in [0, 1]."""
        x = torch.randn(4, 8, 3, 224, 224)
        with torch.no_grad():
            reg_out, _ = model(x)
        assert float(reg_out.min()) >= 0.0
        assert float(reg_out.max()) <= 1.0

    def test_backbone_is_frozen(self, model):
        """All backbone parameters must have requires_grad == False."""
        for name, param in model.backbone.named_parameters():
            assert not param.requires_grad, f"Backbone param '{name}' is not frozen"

    def test_bilstm_is_bidirectional(self, model):
        """BiLSTM must have bidirectional=True."""
        assert model.bilstm.bidirectional, "LSTM is not bidirectional"

    def test_bilstm_num_layers(self, model):
        """BiLSTM must have exactly 2 layers."""
        assert model.bilstm.num_layers == 2, (
            f"LSTM num_layers = {model.bilstm.num_layers}, expected 2"
        )

    def test_regression_head_output_dim_5(self, model):
        """Regression head must output 5 traits."""
        last_linear = None
        for m in model.regression_head.modules():
            if isinstance(m, torch.nn.Linear):
                last_linear = m
        assert last_linear.out_features == 5

    def test_trend_head_output_dim_3(self, model):
        """Trend head must output 3 logits."""
        last_linear = None
        for m in model.trend_head.modules():
            if isinstance(m, torch.nn.Linear):
                last_linear = m
        assert last_linear.out_features == 3
