"""
Denoising Diffusion Implicit Model (DDIM) – core diffusion process.

Reference: Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
           https://arxiv.org/abs/2010.02502

Key concepts
------------
Forward process (q):
    q(x_t | x_0) = N(sqrt(ᾱ_t) · x_0, (1 - ᾱ_t) · I)

where ᾱ_t = ∏_{s=1}^{t} α_s  and  α_t = 1 - β_t.

Reverse DDIM step (deterministic, η = 0):
    x_{t-1} = sqrt(ᾱ_{t-1}) · f_θ(x_t)
             + sqrt(1 - ᾱ_{t-1} - σ_t²) · ε_θ(x_t, t)
             + σ_t · z

where:
    f_θ(x_t) = (x_t - sqrt(1 - ᾱ_t) · ε_θ(x_t, t)) / sqrt(ᾱ_t)   (predicted x_0)
    σ_t = η · sqrt((1 - ᾱ_{t-1}) / (1 - ᾱ_t)) · sqrt(1 - ᾱ_t / ᾱ_{t-1})
    z ~ N(0, I)

Setting η = 0 gives the fully deterministic DDIM sampler.
Setting η = 1 recovers DDPM (stochastic).
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Noise schedules
# ---------------------------------------------------------------------------

def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4,
                          beta_end: float = 0.02) -> torch.Tensor:
    """Linearly spaced β schedule from DDPM (Ho et al., 2020)."""
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine β schedule from Improved DDPM (Nichol & Dhariwal, 2021).

    Produces a smoother α̅ curve that avoids noising the image too quickly.
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=0.0, max=0.999)


# ---------------------------------------------------------------------------
# DDIM class
# ---------------------------------------------------------------------------

class DDIM:
    """Manages the DDIM forward / reverse diffusion process.

    Parameters
    ----------
    timesteps : int
        Total number of diffusion steps T (training noise levels).
    beta_schedule : str
        "linear" or "cosine".
    beta_start, beta_end : float
        Only used for the linear schedule.
    device : str or torch.device
        Device to store the schedule buffers on.
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cpu",
    ) -> None:
        self.timesteps = timesteps
        self.device = torch.device(device)

        # --- Build noise schedule ----------------------------------------- #
        if beta_schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        elif beta_schedule == "linear":
            betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule!r}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0]), alphas_cumprod[:-1]]
        )

        # Store all schedule tensors on the target device
        self.register("betas", betas)
        self.register("alphas", alphas)
        self.register("alphas_cumprod", alphas_cumprod)
        self.register("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register("sqrt_one_minus_alphas_cumprod",
                      (1.0 - alphas_cumprod).sqrt())
        self.register("log_one_minus_alphas_cumprod",
                      torch.log(1.0 - alphas_cumprod))
        self.register("sqrt_recip_alphas_cumprod",
                      (1.0 / alphas_cumprod).sqrt())
        self.register("sqrt_recipm1_alphas_cumprod",
                      (1.0 / alphas_cumprod - 1).sqrt())

    # ---------------------------------------------------------------------- #
    # Helpers
    # ---------------------------------------------------------------------- #

    def register(self, name: str, tensor: torch.Tensor) -> None:
        """Store a schedule tensor as an instance attribute (on correct device)."""
        setattr(self, name, tensor.to(self.device))

    @staticmethod
    def _extract(tensor: torch.Tensor, t: torch.Tensor,
                 x_shape: torch.Size) -> torch.Tensor:
        """Gather schedule values at indices *t* and reshape for broadcasting."""
        batch = t.shape[0]
        out = tensor.gather(0, t)
        return out.reshape(batch, *((1,) * (len(x_shape) - 1)))

    # ---------------------------------------------------------------------- #
    # Forward process  q(x_t | x_0)
    # ---------------------------------------------------------------------- #

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample x_t given x_0 and t using the closed-form forward distribution.

        x_t = sqrt(ᾱ_t) · x_0  +  sqrt(1 - ᾱ_t) · ε,   ε ~ N(0, I)
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_alpha_bar = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )
        return sqrt_alpha_bar * x_0 + sqrt_one_minus * noise

    def predict_x0_from_noise(
        self, x_t: torch.Tensor, t: torch.Tensor, noise_pred: torch.Tensor
    ) -> torch.Tensor:
        """Reconstruct the predicted x_0 from the predicted noise ε_θ.

        f_θ(x_t) = (x_t - sqrt(1-ᾱ_t) · ε_θ) / sqrt(ᾱ_t)
        """
        sqrt_recip = self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        sqrt_recipm1 = self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        return sqrt_recip * x_t - sqrt_recipm1 * noise_pred

    def predict_noise_from_x0(
        self, x_t: torch.Tensor, t: torch.Tensor, x_0_pred: torch.Tensor
    ) -> torch.Tensor:
        """Recover predicted noise from predicted x_0 (inverse of above)."""
        sqrt_recip = self._extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape)
        sqrt_recipm1 = self._extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        return (sqrt_recip * x_t - x_0_pred) / sqrt_recipm1

    # ---------------------------------------------------------------------- #
    # Training loss
    # ---------------------------------------------------------------------- #

    def p_losses(
        self,
        model: nn.Module,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the simplified diffusion training loss.

        L_simple = E[|| ε - ε_θ(x_t, t) ||²]

        Parameters
        ----------
        model : nn.Module
            The noise-prediction network ε_θ.
        x_0 : Tensor [B, C, H, W]
            Clean images.
        t : Tensor [B]
            Randomly sampled time steps in [0, T-1].
        noise : Tensor, optional
            If None, fresh Gaussian noise is sampled.
        class_labels : Tensor [B], optional
            Integer class labels for conditional models.
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        x_t = self.q_sample(x_0, t, noise=noise)

        # Forward through the score network
        if class_labels is not None:
            noise_pred = model(x_t, t, class_labels=class_labels)
        else:
            noise_pred = model(x_t, t)

        return nn.functional.mse_loss(noise_pred, noise)

    # ---------------------------------------------------------------------- #
    # DDIM sampling (reverse process)
    # ---------------------------------------------------------------------- #

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        ddim_steps: int = 50,
        eta: float = 0.0,
        class_labels: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
        device: Optional[torch.device] = None,
        progress: bool = True,
    ) -> torch.Tensor:
        """Generate samples using the DDIM reverse process.

        Parameters
        ----------
        model : nn.Module
            Trained noise-prediction network.
        shape : tuple
            Shape of the generated tensor, e.g. (B, C, H, W).
        ddim_steps : int
            Number of denoising steps (can be much smaller than T).
        eta : float
            Stochasticity factor.  0 = deterministic DDIM, 1 = DDPM.
        class_labels : Tensor [B], optional
            Class labels for conditional sampling.
        guidance_scale : float
            Classifier-free guidance weight (1.0 = no guidance).
        progress : bool
            Show a tqdm progress bar.
        """
        if device is None:
            device = self.device

        model.eval()

        # Build the sub-sequence of diffusion time steps
        step_indices = self._ddim_step_indices(ddim_steps)

        x = torch.randn(shape, device=device)

        iterator = list(reversed(range(len(step_indices))))
        if progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, desc="DDIM sampling")
            except ImportError:
                pass

        for i in iterator:
            t_idx = step_indices[i]
            t_prev_idx = step_indices[i - 1] if i > 0 else -1

            t_batch = torch.full((shape[0],), t_idx, device=device,
                                 dtype=torch.long)

            # Predict noise
            if class_labels is not None and guidance_scale > 1.0:
                noise_pred = self._classifier_free_guidance(
                    model, x, t_batch, class_labels, guidance_scale
                )
            elif class_labels is not None:
                noise_pred = model(x, t_batch, class_labels=class_labels)
            else:
                noise_pred = model(x, t_batch)

            # Compute α̅_t and α̅_{t-1}
            alpha_bar_t = self.alphas_cumprod[t_idx]
            alpha_bar_prev = (
                self.alphas_cumprod[t_prev_idx]
                if t_prev_idx >= 0
                else torch.tensor(1.0, device=device)
            )

            x = self._ddim_step(
                x, noise_pred, alpha_bar_t, alpha_bar_prev, eta
            )

        return x

    def _ddim_step_indices(self, ddim_steps: int) -> List[int]:
        """Return a sub-sequence of [0, T) with *ddim_steps* evenly spaced steps."""
        c = self.timesteps // ddim_steps
        return list(range(0, self.timesteps, c))[:ddim_steps]

    def _ddim_step(
        self,
        x_t: torch.Tensor,
        noise_pred: torch.Tensor,
        alpha_bar_t: torch.Tensor,
        alpha_bar_prev: torch.Tensor,
        eta: float,
    ) -> torch.Tensor:
        """Apply a single DDIM denoising step."""
        # Predicted x_0
        pred_x0 = (x_t - (1 - alpha_bar_t).sqrt() * noise_pred) / alpha_bar_t.sqrt()
        pred_x0 = pred_x0.clamp(-1, 1)

        # Direction pointing to x_t
        sigma_t = (
            eta
            * ((1 - alpha_bar_prev) / (1 - alpha_bar_t)).sqrt()
            * (1 - alpha_bar_t / alpha_bar_prev).sqrt()
        )
        dir_x_t = (1 - alpha_bar_prev - sigma_t ** 2).clamp(min=0).sqrt() * noise_pred

        # Random noise (zero when eta == 0)
        noise = torch.randn_like(x_t) if eta > 0 else torch.zeros_like(x_t)

        return alpha_bar_prev.sqrt() * pred_x0 + dir_x_t + sigma_t * noise

    def _classifier_free_guidance(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        class_labels: torch.Tensor,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Classifier-free guidance: combine conditional and unconditional preds."""
        # Unconditional prediction – pass null label (index = num_classes)
        null_labels = torch.full_like(class_labels, model.num_classes)
        noise_uncond = model(x_t, t, class_labels=null_labels)
        noise_cond = model(x_t, t, class_labels=class_labels)
        return noise_uncond + guidance_scale * (noise_cond - noise_uncond)

    # ---------------------------------------------------------------------- #
    # Convenience: DDPM-style stochastic sampling (η = 1)
    # ---------------------------------------------------------------------- #

    @torch.no_grad()
    def ddpm_sample(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        class_labels: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        progress: bool = True,
    ) -> torch.Tensor:
        """Full DDPM stochastic reverse process (η = 1, all T steps)."""
        return self.ddim_sample(
            model=model,
            shape=shape,
            ddim_steps=self.timesteps,
            eta=1.0,
            class_labels=class_labels,
            device=device,
            progress=progress,
        )
