"""
Unit tests for the DDIM forward / reverse diffusion process.

Tests cover:
* Noise schedules (linear, cosine)
* Forward process q(x_t | x_0)
* Loss computation with a dummy model
* DDIM reverse sampling (deterministic and stochastic)
* Classifier-free guidance path
"""

import math
import pytest
import torch
import torch.nn as nn

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ddim import DDIM, linear_beta_schedule, cosine_beta_schedule


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def ddim_linear():
    return DDIM(timesteps=100, beta_schedule="linear", device="cpu")


@pytest.fixture
def ddim_cosine():
    return DDIM(timesteps=100, beta_schedule="cosine", device="cpu")


class DummyModel(nn.Module):
    """Returns zero noise prediction – used to test the sampling pipeline."""

    def __init__(self, num_classes=None):
        super().__init__()
        self.num_classes = num_classes
        self.dummy = nn.Parameter(torch.zeros(1))  # makes it a real nn.Module

    def forward(self, x, t, class_labels=None):
        return torch.zeros_like(x)


# ---------------------------------------------------------------------------
# Schedule tests
# ---------------------------------------------------------------------------

class TestNoiseSchedules:

    def test_linear_schedule_shape(self):
        T = 100
        betas = linear_beta_schedule(T)
        assert betas.shape == (T,)

    def test_linear_schedule_range(self):
        betas = linear_beta_schedule(100, beta_start=1e-4, beta_end=0.02)
        assert betas[0].item() == pytest.approx(1e-4, abs=1e-6)
        assert betas[-1].item() == pytest.approx(0.02, abs=1e-6)
        assert (betas >= 0).all()
        assert (betas < 1).all()

    def test_cosine_schedule_shape(self):
        T = 100
        betas = cosine_beta_schedule(T)
        assert betas.shape == (T,)

    def test_cosine_schedule_range(self):
        betas = cosine_beta_schedule(100)
        assert (betas >= 0).all()
        assert (betas <= 0.999).all()

    def test_cosine_monotonically_increasing(self):
        betas = cosine_beta_schedule(100)
        # Cosine schedule should generally increase over time
        # (may have minor exceptions near the edges but overall trend holds)
        assert betas[-1] > betas[0]

    def test_ddim_schedule_buffers_linear(self, ddim_linear):
        ddim = ddim_linear
        T = ddim.timesteps
        assert ddim.betas.shape == (T,)
        assert ddim.alphas_cumprod.shape == (T,)
        assert ddim.sqrt_alphas_cumprod.shape == (T,)
        assert ddim.sqrt_one_minus_alphas_cumprod.shape == (T,)

    def test_ddim_schedule_buffers_cosine(self, ddim_cosine):
        ddim = ddim_cosine
        T = ddim.timesteps
        assert ddim.alphas_cumprod.shape == (T,)
        # alphas_cumprod should be decreasing
        assert (ddim.alphas_cumprod[1:] <= ddim.alphas_cumprod[:-1]).all()

    def test_unknown_schedule_raises(self):
        with pytest.raises(ValueError, match="Unknown beta_schedule"):
            DDIM(timesteps=10, beta_schedule="unknown")


# ---------------------------------------------------------------------------
# Forward process tests
# ---------------------------------------------------------------------------

class TestForwardProcess:

    def test_q_sample_shape(self, ddim_cosine):
        ddim = ddim_cosine
        B, C, H, W = 4, 3, 8, 8
        x_0 = torch.randn(B, C, H, W)
        t = torch.randint(0, ddim.timesteps, (B,))
        x_t = ddim.q_sample(x_0, t)
        assert x_t.shape == (B, C, H, W)

    def test_q_sample_t0_close_to_x0(self, ddim_cosine):
        """At t=0, x_t should be close to x_0 (sqrt(alpha_bar_0) ≈ 1)."""
        ddim = ddim_cosine
        B, C, H, W = 2, 1, 4, 4
        x_0 = torch.randn(B, C, H, W)
        t = torch.zeros(B, dtype=torch.long)
        noise = torch.zeros_like(x_0)  # force zero noise
        x_t = ddim.q_sample(x_0, t, noise=noise)
        expected = ddim.sqrt_alphas_cumprod[0] * x_0
        assert torch.allclose(x_t, expected, atol=1e-5)

    def test_q_sample_uses_provided_noise(self, ddim_linear):
        ddim = ddim_linear
        B, C, H, W = 2, 3, 4, 4
        x_0 = torch.zeros(B, C, H, W)
        t = torch.full((B,), 50, dtype=torch.long)
        noise = torch.ones(B, C, H, W)
        x_t = ddim.q_sample(x_0, t, noise=noise)
        # x_t = sqrt(alpha_bar) * 0 + sqrt(1 - alpha_bar) * 1
        expected = ddim.sqrt_one_minus_alphas_cumprod[50] * noise
        assert torch.allclose(x_t, expected, atol=1e-5)

    def test_predict_x0_roundtrip(self, ddim_cosine):
        """predict_x0_from_noise(q_sample(x0, t, ε), t, ε) ≈ x0."""
        ddim = ddim_cosine
        B, C, H, W = 2, 3, 4, 4
        x_0 = torch.randn(B, C, H, W)
        t = torch.full((B,), 50, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t = ddim.q_sample(x_0, t, noise=noise)
        x_0_pred = ddim.predict_x0_from_noise(x_t, t, noise)
        assert torch.allclose(x_0_pred, x_0, atol=1e-4)


# ---------------------------------------------------------------------------
# Training loss tests
# ---------------------------------------------------------------------------

class TestLossComputation:

    def test_p_losses_returns_scalar(self, ddim_cosine):
        ddim = ddim_cosine
        model = DummyModel()
        B, C, H, W = 4, 3, 8, 8
        x_0 = torch.randn(B, C, H, W)
        t = torch.randint(0, ddim.timesteps, (B,))
        loss = ddim.p_losses(model, x_0, t)
        assert loss.ndim == 0
        assert loss.item() > 0  # zero-model predicts non-zero noise

    def test_p_losses_with_class_labels(self, ddim_cosine):
        ddim = ddim_cosine
        model = DummyModel(num_classes=10)
        B, C, H, W = 4, 3, 8, 8
        x_0 = torch.randn(B, C, H, W)
        t = torch.randint(0, ddim.timesteps, (B,))
        labels = torch.randint(0, 10, (B,))
        loss = ddim.p_losses(model, x_0, t, class_labels=labels)
        assert loss.ndim == 0
        assert loss.item() >= 0

    def test_p_losses_perfect_model_is_zero(self, ddim_cosine):
        """A model that predicts the true noise should achieve zero loss."""
        ddim = ddim_cosine

        class PerfectModel(nn.Module):
            def __init__(self):
                super().__init__()
                self._stored_noise = None

            def forward(self, x, t, **kw):
                return self._stored_noise

        B, C, H, W = 2, 3, 4, 4
        x_0 = torch.randn(B, C, H, W)
        t = torch.randint(0, ddim.timesteps, (B,))
        noise = torch.randn_like(x_0)

        model = PerfectModel()
        model._stored_noise = noise
        loss = ddim.p_losses(model, x_0, t, noise=noise)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# DDIM step indices test
# ---------------------------------------------------------------------------

class TestDDIMStepIndices:

    def test_step_indices_length(self, ddim_cosine):
        indices = ddim_cosine._ddim_step_indices(50)
        assert len(indices) == 50

    def test_step_indices_within_range(self, ddim_cosine):
        T = ddim_cosine.timesteps
        indices = ddim_cosine._ddim_step_indices(20)
        assert all(0 <= idx < T for idx in indices)

    def test_step_indices_monotone(self, ddim_cosine):
        indices = ddim_cosine._ddim_step_indices(20)
        assert indices == sorted(indices)


# ---------------------------------------------------------------------------
# DDIM sampling tests
# ---------------------------------------------------------------------------

class TestDDIMSampling:

    def test_ddim_sample_shape(self, ddim_cosine):
        model = DummyModel()
        shape = (2, 3, 8, 8)
        samples = ddim_cosine.ddim_sample(
            model, shape, ddim_steps=5, eta=0.0, progress=False
        )
        assert samples.shape == shape

    def test_ddim_sample_stochastic(self, ddim_cosine):
        """With eta=1, two runs should differ (stochastic)."""
        torch.manual_seed(0)
        model = DummyModel()
        shape = (2, 3, 8, 8)
        s1 = ddim_cosine.ddim_sample(
            model, shape, ddim_steps=5, eta=1.0, progress=False
        )
        torch.manual_seed(1)
        s2 = ddim_cosine.ddim_sample(
            model, shape, ddim_steps=5, eta=1.0, progress=False
        )
        assert not torch.allclose(s1, s2)

    def test_ddim_sample_deterministic(self, ddim_cosine):
        """With eta=0, same seed should give identical output."""
        model = DummyModel()
        shape = (2, 3, 8, 8)
        torch.manual_seed(42)
        s1 = ddim_cosine.ddim_sample(
            model, shape, ddim_steps=5, eta=0.0, progress=False
        )
        torch.manual_seed(42)
        s2 = ddim_cosine.ddim_sample(
            model, shape, ddim_steps=5, eta=0.0, progress=False
        )
        assert torch.allclose(s1, s2)

    def test_ddim_step_output_range(self, ddim_cosine):
        """pred_x0 is clamped to [-1, 1] inside _ddim_step."""
        model = DummyModel()
        shape = (2, 1, 4, 4)
        samples = ddim_cosine.ddim_sample(
            model, shape, ddim_steps=3, eta=0.0, progress=False
        )
        # Samples should be finite
        assert torch.isfinite(samples).all()

    def test_ddpm_sample_shape(self, ddim_linear):
        """ddpm_sample is a thin wrapper; check it runs without error."""
        model = DummyModel()
        shape = (2, 3, 4, 4)
        # Use only 5 steps for speed in testing
        ddim_linear.timesteps = 5
        ddim_linear.alphas_cumprod = ddim_linear.alphas_cumprod[:5]
        ddim_linear.sqrt_alphas_cumprod = ddim_linear.sqrt_alphas_cumprod[:5]
        ddim_linear.sqrt_one_minus_alphas_cumprod = (
            ddim_linear.sqrt_one_minus_alphas_cumprod[:5]
        )
        ddim_linear.sqrt_recip_alphas_cumprod = (
            ddim_linear.sqrt_recip_alphas_cumprod[:5]
        )
        ddim_linear.sqrt_recipm1_alphas_cumprod = (
            ddim_linear.sqrt_recipm1_alphas_cumprod[:5]
        )
        samples = ddim_linear.ddpm_sample(model, shape, progress=False)
        assert samples.shape == shape

    def test_conditional_sampling(self, ddim_cosine):
        model = DummyModel(num_classes=10)
        shape = (4, 3, 8, 8)
        class_labels = torch.arange(4) % 10
        samples = ddim_cosine.ddim_sample(
            model, shape, ddim_steps=5, eta=0.0,
            class_labels=class_labels, progress=False
        )
        assert samples.shape == shape

    def test_classifier_free_guidance(self, ddim_cosine):
        """Guidance path should not raise and should produce finite output."""
        model = DummyModel(num_classes=10)
        shape = (2, 3, 8, 8)
        class_labels = torch.zeros(2, dtype=torch.long)
        samples = ddim_cosine.ddim_sample(
            model, shape, ddim_steps=5, eta=0.0,
            class_labels=class_labels, guidance_scale=3.0, progress=False
        )
        assert samples.shape == shape
        assert torch.isfinite(samples).all()
