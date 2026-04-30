"""
Standard U-Net score network with sinusoidal time embeddings and self-attention.

Architecture
------------
* Encoder: series of ResNet down-blocks, with self-attention inserted at
  specified image resolutions.
* Bottleneck: ResNet block → self-attention → ResNet block.
* Decoder: series of ResNet up-blocks with skip connections, mirroring the
  encoder.

Time conditioning is achieved by projecting a sinusoidal embedding through
two linear layers (with SiLU activation) and adding the result to each
ResNet block's hidden state via scale-and-shift.

Reference
---------
Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helper: choose a valid number of groups for GroupNorm
# ---------------------------------------------------------------------------

def _num_groups(channels: int, max_groups: int = 32) -> int:
    """Return the largest divisor of *channels* that is <= *max_groups*."""
    for g in range(max_groups, 0, -1):
        if channels % g == 0:
            return g
    return 1


# ---------------------------------------------------------------------------
# Positional / time sinusoidal embedding
# ---------------------------------------------------------------------------

class SinusoidalTimeEmbedding(nn.Module):
    """Maps scalar time-step t to a fixed-dimensional sinusoidal embedding."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


# ---------------------------------------------------------------------------
# Building-block modules
# ---------------------------------------------------------------------------

class ResNetBlock(nn.Module):
    """Pre-activation ResNet block with time-embedding conditioning.

    The time embedding is projected to `out_channels * 2` and used to
    modulate the residual path via scale-and-shift after the first GroupNorm.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.1,
        num_groups: int = 32,
    ) -> None:
        super().__init__()
        num_groups_in = _num_groups(in_channels, num_groups)
        num_groups_out = _num_groups(out_channels, num_groups)
        self.norm1 = nn.GroupNorm(num_groups_in, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_proj = nn.Linear(time_emb_dim, out_channels * 2)
        self.norm2 = nn.GroupNorm(num_groups_out, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # Skip connection
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(x))
        h = self.conv1(h)

        # Scale-and-shift from time embedding
        scale, shift = self.time_proj(F.silu(t_emb)).chunk(2, dim=-1)
        h = h * (scale[..., None, None] + 1) + shift[..., None, None]

        h = F.silu(self.norm2(h))
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.skip(x)


class SelfAttentionBlock(nn.Module):
    """Multi-head self-attention applied to spatial feature maps.

    The spatial dimensions are flattened to a sequence, attention is
    computed, and the result is reshaped back.
    """

    def __init__(self, channels: int, num_heads: int = 4,
                 num_groups: int = 32) -> None:
        super().__init__()
        # Ensure num_heads divides channels
        while channels % num_heads != 0 and num_heads > 1:
            num_heads //= 2
        self.norm = nn.GroupNorm(_num_groups(channels, num_groups), channels)
        self.attn = nn.MultiheadAttention(
            channels, num_heads, batch_first=True
        )
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        # Flatten spatial dims to sequence
        h = h.reshape(B, C, H * W).permute(0, 2, 1)   # (B, HW, C)
        h, _ = self.attn(h, h, h)
        h = h.permute(0, 2, 1).reshape(B, C, H, W)
        return x + self.proj_out(h)


class Downsample(nn.Module):
    """Strided convolution that halves the spatial resolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Nearest-neighbour upsampling followed by a convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------

class UNet(nn.Module):
    """Standard U-Net noise-prediction network with self-attention.

    Parameters
    ----------
    in_channels : int
        Number of input image channels (e.g. 3 for RGB).
    model_channels : int
        Base channel width; multiplied by ``channel_multipliers`` at each level.
    out_channels : int
        Number of output channels (same as ``in_channels`` for noise prediction).
    channel_multipliers : list of int
        Width multiplier at each resolution level.
    num_res_blocks : int
        Number of ResNet blocks per resolution level.
    attention_resolutions : list of int
        Image spatial sizes (e.g. [16, 8]) at which to insert self-attention.
    dropout : float
        Dropout probability inside ResNet blocks.
    image_size : int
        Input image size (used only to determine attention positions).
    """

    def __init__(
        self,
        in_channels: int = 3,
        model_channels: int = 128,
        out_channels: int = 3,
        channel_multipliers: Optional[List[int]] = None,
        num_res_blocks: int = 2,
        attention_resolutions: Optional[List[int]] = None,
        dropout: float = 0.1,
        image_size: int = 32,
    ) -> None:
        super().__init__()

        if channel_multipliers is None:
            channel_multipliers = [1, 2, 2, 2]
        if attention_resolutions is None:
            attention_resolutions = [16, 8]

        self.image_size = image_size
        time_emb_dim = model_channels * 4

        # ------------------------------------------------------------------ #
        # Time embedding MLP
        # ------------------------------------------------------------------ #
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(model_channels),
            nn.Linear(model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # ------------------------------------------------------------------ #
        # Encoder (downsampling path)
        # ------------------------------------------------------------------ #
        channels = [model_channels * m for m in channel_multipliers]
        self.input_conv = nn.Conv2d(in_channels, model_channels, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        in_ch = model_channels
        current_res = image_size
        skip_channels: List[int] = [in_ch]

        for level, out_ch in enumerate(channels):
            use_attn = current_res in attention_resolutions
            for _ in range(num_res_blocks):
                block = ResNetBlock(in_ch, out_ch, time_emb_dim, dropout)
                self.down_blocks.append(block)
                if use_attn:
                    self.down_blocks.append(SelfAttentionBlock(out_ch))
                else:
                    self.down_blocks.append(nn.Identity())
                skip_channels.append(out_ch)
                in_ch = out_ch

            if level < len(channels) - 1:
                self.down_samples.append(Downsample(in_ch))
                skip_channels.append(in_ch)
                current_res //= 2
            else:
                self.down_samples.append(nn.Identity())

        # ------------------------------------------------------------------ #
        # Bottleneck
        # ------------------------------------------------------------------ #
        mid_ch = channels[-1]
        self.mid_block1 = ResNetBlock(mid_ch, mid_ch, time_emb_dim, dropout)
        self.mid_attn = SelfAttentionBlock(mid_ch)
        self.mid_block2 = ResNetBlock(mid_ch, mid_ch, time_emb_dim, dropout)

        # ------------------------------------------------------------------ #
        # Decoder (upsampling path)
        # ------------------------------------------------------------------ #
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        current_res = image_size // (2 ** (len(channels) - 1))

        for level, out_ch in enumerate(reversed(channels)):
            use_attn = current_res in attention_resolutions
            for i in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                block = ResNetBlock(in_ch + skip_ch, out_ch, time_emb_dim, dropout)
                self.up_blocks.append(block)
                if use_attn:
                    self.up_blocks.append(SelfAttentionBlock(out_ch))
                else:
                    self.up_blocks.append(nn.Identity())
                in_ch = out_ch

            if level < len(channels) - 1:
                self.up_samples.append(Upsample(in_ch))
                current_res *= 2
            else:
                self.up_samples.append(nn.Identity())

        # ------------------------------------------------------------------ #
        # Output projection
        # ------------------------------------------------------------------ #
        self.out_norm = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.out_conv = nn.Conv2d(in_ch, out_channels, 3, padding=1)

        # Store for use in forward()
        self._num_levels = len(channels)
        self._num_res_blocks = num_res_blocks

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                **kwargs) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor [B, C, H, W]
            Noisy image at step t.
        t : Tensor [B]
            Integer time steps.

        Returns
        -------
        Tensor [B, C, H, W]
            Predicted noise ε_θ(x_t, t).
        """
        t_emb = self.time_embedding(t)

        # Encoder
        h = self.input_conv(x)
        skips = [h]
        block_idx = 0

        for level in range(self._num_levels):
            for _ in range(self._num_res_blocks):
                res_block = self.down_blocks[block_idx]
                attn_block = self.down_blocks[block_idx + 1]
                block_idx += 2

                h = res_block(h, t_emb)
                if not isinstance(attn_block, nn.Identity):
                    h = attn_block(h)
                skips.append(h)

            h = self.down_samples[level](h)
            if level < self._num_levels - 1:
                skips.append(h)

        # Bottleneck
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # Decoder
        block_idx = 0
        for level in range(self._num_levels):
            for i in range(self._num_res_blocks + 1):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                res_block = self.up_blocks[block_idx]
                attn_block = self.up_blocks[block_idx + 1]
                block_idx += 2

                h = res_block(h, t_emb)
                if not isinstance(attn_block, nn.Identity):
                    h = attn_block(h)

            h = self.up_samples[level](h)

        return self.out_conv(F.silu(self.out_norm(h)))
