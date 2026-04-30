"""
Unit tests for the three DDIM score network architectures.

Tests cover:
* Forward pass shapes
* Time-embedding conditioning
* Class-conditioning (ConditionalUNet)
* Guidance-dropout during training (ConditionalUNet)
* build_model factory function
* EMA utility
"""

import pytest
import torch
import torch.nn as nn

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from models import UNet, SimpleUNet, ConditionalUNet, build_model
from models.unet import SinusoidalTimeEmbedding, ResNetBlock, SelfAttentionBlock
from config import TrainingConfig
from utils import EMA


# ---------------------------------------------------------------------------
# Small architecture parameters (fast to run in tests)
# ---------------------------------------------------------------------------

SMALL_KWARGS = dict(
    in_channels=3,
    model_channels=16,
    out_channels=3,
    channel_multipliers=[1, 2],
    num_res_blocks=1,
    dropout=0.0,
)

IMAGE_SIZE = 16   # small spatial size


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_batch(B=2, C=3, H=16, W=16):
    x = torch.randn(B, C, H, W)
    t = torch.randint(0, 100, (B,))
    return x, t


# ---------------------------------------------------------------------------
# Building-block tests
# ---------------------------------------------------------------------------

class TestBuildingBlocks:

    def test_sinusoidal_embedding_shape(self):
        emb = SinusoidalTimeEmbedding(64)
        t = torch.arange(4)
        out = emb(t)
        assert out.shape == (4, 64)

    def test_sinusoidal_embedding_different_steps(self):
        emb = SinusoidalTimeEmbedding(64)
        t1 = torch.tensor([0])
        t2 = torch.tensor([500])
        assert not torch.allclose(emb(t1), emb(t2))

    def test_resnet_block_same_channels(self):
        block = ResNetBlock(16, 16, time_emb_dim=64, dropout=0.0)
        x = torch.randn(2, 16, 8, 8)
        t_emb = torch.randn(2, 64)
        out = block(x, t_emb)
        assert out.shape == (2, 16, 8, 8)

    def test_resnet_block_change_channels(self):
        block = ResNetBlock(16, 32, time_emb_dim=64, dropout=0.0)
        x = torch.randn(2, 16, 8, 8)
        t_emb = torch.randn(2, 64)
        out = block(x, t_emb)
        assert out.shape == (2, 32, 8, 8)

    def test_self_attention_block_shape(self):
        attn = SelfAttentionBlock(16, num_heads=2)
        x = torch.randn(2, 16, 8, 8)
        out = attn(x)
        assert out.shape == x.shape

    def test_self_attention_residual(self):
        """Output should differ from input (non-trivial transformation)."""
        attn = SelfAttentionBlock(16, num_heads=2)
        x = torch.randn(2, 16, 8, 8)
        out = attn(x)
        # With random weights the output should not be exactly equal to input
        assert not torch.allclose(out, x)


# ---------------------------------------------------------------------------
# UNet tests
# ---------------------------------------------------------------------------

class TestUNet:

    @pytest.fixture
    def model(self):
        return UNet(
            **SMALL_KWARGS,
            attention_resolutions=[IMAGE_SIZE // 2],
            image_size=IMAGE_SIZE,
        )

    def test_output_shape(self, model):
        x, t = make_batch()
        out = model(x, t)
        assert out.shape == x.shape

    def test_output_differs_by_timestep(self, model):
        """Conditioning on different t should produce different outputs."""
        x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        t1 = torch.tensor([0])
        t2 = torch.tensor([50])
        out1 = model(x, t1)
        out2 = model(x, t2)
        assert not torch.allclose(out1, out2)

    def test_output_is_finite(self, model):
        x, t = make_batch()
        out = model(x, t)
        assert torch.isfinite(out).all()

    def test_accepts_kwargs(self, model):
        """Extra kwargs (e.g. class_labels) should be silently ignored."""
        x, t = make_batch()
        out = model(x, t, class_labels=torch.zeros(2, dtype=torch.long))
        assert out.shape == x.shape

    def test_parameter_count_positive(self, model):
        n = sum(p.numel() for p in model.parameters())
        assert n > 0

    def test_gradient_flows(self, model):
        x, t = make_batch()
        out = model(x, t)
        loss = out.mean()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


# ---------------------------------------------------------------------------
# SimpleUNet tests
# ---------------------------------------------------------------------------

class TestSimpleUNet:

    @pytest.fixture
    def model(self):
        return SimpleUNet(**SMALL_KWARGS)

    def test_output_shape(self, model):
        x, t = make_batch()
        out = model(x, t)
        assert out.shape == x.shape

    def test_output_is_finite(self, model):
        x, t = make_batch()
        out = model(x, t)
        assert torch.isfinite(out).all()

    def test_fewer_params_than_unet(self):
        """SimpleUNet should have fewer parameters than the full UNet."""
        simple = SimpleUNet(**SMALL_KWARGS)
        full = UNet(
            **SMALL_KWARGS,
            attention_resolutions=[IMAGE_SIZE // 2],
            image_size=IMAGE_SIZE,
        )
        n_simple = sum(p.numel() for p in simple.parameters())
        n_full = sum(p.numel() for p in full.parameters())
        assert n_simple <= n_full

    def test_gradient_flows(self, model):
        x, t = make_batch()
        out = model(x, t)
        out.mean().backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_extra_kwargs_ignored(self, model):
        x, t = make_batch()
        out = model(x, t, attention_resolutions=[], some_other_kwarg=True)
        assert out.shape == x.shape


# ---------------------------------------------------------------------------
# ConditionalUNet tests
# ---------------------------------------------------------------------------

class TestConditionalUNet:

    NUM_CLASSES = 5

    @pytest.fixture
    def model(self):
        return ConditionalUNet(
            num_classes=self.NUM_CLASSES,
            attention_resolutions=[IMAGE_SIZE // 2],
            image_size=IMAGE_SIZE,
            guidance_dropout=0.1,
            **SMALL_KWARGS,
        )

    def test_output_shape(self, model):
        x, t = make_batch()
        labels = torch.randint(0, self.NUM_CLASSES, (2,))
        out = model(x, t, class_labels=labels)
        assert out.shape == x.shape

    def test_output_without_labels(self, model):
        """Passing no labels should use null token (unconditional)."""
        x, t = make_batch()
        out = model(x, t)
        assert out.shape == x.shape

    def test_output_differs_by_class(self, model):
        """Same image + time, different class → different prediction."""
        model.eval()
        x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        t = torch.tensor([10])
        out_c0 = model(x, t, class_labels=torch.tensor([0]))
        out_c1 = model(x, t, class_labels=torch.tensor([1]))
        assert not torch.allclose(out_c0, out_c1)

    def test_null_label_token_in_range(self, model):
        """Null label index = num_classes; must be valid for embedding table."""
        x, t = make_batch(B=1)
        null_labels = torch.tensor([self.NUM_CLASSES])
        out = model(x, t, class_labels=null_labels)
        assert out.shape == x.shape

    def test_guidance_dropout_in_train_mode(self, model):
        """With guidance_dropout > 0 in train mode, at least some labels
        should be overridden; the forward pass must still succeed."""
        model.train()
        x, t = make_batch(B=8)
        labels = torch.zeros(8, dtype=torch.long)
        out = model(x, t, class_labels=labels)
        assert out.shape == x.shape

    def test_gradient_flows(self, model):
        x, t = make_batch()
        labels = torch.randint(0, self.NUM_CLASSES, (2,))
        out = model(x, t, class_labels=labels)
        out.mean().backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_output_is_finite(self, model):
        x, t = make_batch()
        labels = torch.randint(0, self.NUM_CLASSES, (2,))
        out = model(x, t, class_labels=labels)
        assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# build_model factory tests
# ---------------------------------------------------------------------------

class TestBuildModel:

    def test_build_unet(self):
        cfg = TrainingConfig(
            model_type="unet",
            num_channels=3,
            model_channels=16,
            channel_multipliers=[1, 2],
            num_res_blocks=1,
            dropout=0.0,
            image_size=IMAGE_SIZE,
            attention_resolutions=[IMAGE_SIZE // 2],
        )
        model = build_model(cfg)
        assert isinstance(model, UNet)

    def test_build_simple_unet(self):
        cfg = TrainingConfig(
            model_type="simple_unet",
            num_channels=3,
            model_channels=16,
            channel_multipliers=[1, 2],
            num_res_blocks=1,
            dropout=0.0,
            image_size=IMAGE_SIZE,
        )
        model = build_model(cfg)
        assert isinstance(model, SimpleUNet)

    def test_build_conditional_unet(self):
        cfg = TrainingConfig(
            model_type="conditional_unet",
            num_channels=3,
            num_classes=10,
            model_channels=16,
            channel_multipliers=[1, 2],
            num_res_blocks=1,
            dropout=0.0,
            image_size=IMAGE_SIZE,
            attention_resolutions=[IMAGE_SIZE // 2],
        )
        model = build_model(cfg)
        assert isinstance(model, ConditionalUNet)

    def test_build_conditional_unet_requires_num_classes(self):
        cfg = TrainingConfig(
            model_type="conditional_unet",
            num_channels=3,
            num_classes=None,
            model_channels=16,
            channel_multipliers=[1, 2],
            num_res_blocks=1,
            image_size=IMAGE_SIZE,
        )
        with pytest.raises(ValueError, match="num_classes"):
            build_model(cfg)

    def test_build_unknown_raises(self):
        cfg = TrainingConfig(model_type="unknown_arch")
        with pytest.raises(ValueError, match="Unknown model_type"):
            build_model(cfg)


# ---------------------------------------------------------------------------
# EMA utility tests
# ---------------------------------------------------------------------------

class TestEMA:

    @pytest.fixture
    def model(self):
        m = nn.Linear(4, 4)
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
        return m

    def test_ema_initialises_shadow(self, model):
        ema = EMA(model, decay=0.9)
        assert "weight" in ema.shadow
        assert torch.allclose(ema.shadow["weight"], model.weight.data)

    def test_ema_update_moves_toward_new_params(self, model):
        ema = EMA(model, decay=0.9)
        # Change model weights
        with torch.no_grad():
            model.weight.fill_(2.0)
        ema.update(model)
        # Shadow = 0.9 * 1.0 + 0.1 * 2.0 = 1.1
        expected = 0.9 * 1.0 + 0.1 * 2.0
        assert ema.shadow["weight"].mean().item() == pytest.approx(expected, abs=1e-5)

    def test_apply_and_restore(self, model):
        ema = EMA(model, decay=0.9)
        original_weight = model.weight.data.clone()
        # Manually set shadow to a different value
        ema.shadow["weight"] = torch.full_like(model.weight, 99.0)
        ema.shadow["bias"] = torch.full_like(model.bias, 99.0)

        ema.apply_shadow(model)
        assert model.weight.data.mean().item() == pytest.approx(99.0, abs=1e-5)

        ema.restore(model)
        assert torch.allclose(model.weight.data, original_weight)

    def test_ema_state_dict_roundtrip(self, model):
        ema = EMA(model, decay=0.99)
        state = ema.state_dict()
        new_ema = EMA(model, decay=0.5)  # different decay
        new_ema.load_state_dict(state)
        assert new_ema.decay == 0.99
        assert "weight" in new_ema.shadow
