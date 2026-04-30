"""
Simple U-Net score network *without* self-attention.

This architecture trades generation quality for speed and memory efficiency.
It is useful as a fast baseline, for small images, or when limited GPU
memory is available.

Architecture
------------
* Same encoder / bottleneck / decoder layout as ``UNet``.
* **No self-attention layers** – replaced by identity pass-throughs.
* Lighter weight: fewer parameters, faster iterations.

Use this when you want quick experiments and are willing to accept slightly
lower sample quality compared to the full ``UNet``.
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Re-use shared building blocks from unet.py
# ---------------------------------------------------------------------------

from .unet import (
    SinusoidalTimeEmbedding,
    ResNetBlock,
    Downsample,
    Upsample,
    _num_groups,
)


# ---------------------------------------------------------------------------
# Simple U-Net (no attention)
# ---------------------------------------------------------------------------

class SimpleUNet(nn.Module):
    """Lightweight U-Net score network without self-attention.

    Parameters
    ----------
    in_channels : int
        Number of input image channels.
    model_channels : int
        Base channel width.
    out_channels : int
        Number of output channels (same as ``in_channels``).
    channel_multipliers : list of int
        Width multiplier at each resolution level.
    num_res_blocks : int
        Number of ResNet blocks per resolution level.
    dropout : float
        Dropout probability.
    """

    def __init__(
        self,
        in_channels: int = 3,
        model_channels: int = 64,
        out_channels: int = 3,
        channel_multipliers: Optional[List[int]] = None,
        num_res_blocks: int = 2,
        dropout: float = 0.1,
        **kwargs,   # absorb any extra kwargs (e.g. attention_resolutions)
    ) -> None:
        super().__init__()

        if channel_multipliers is None:
            channel_multipliers = [1, 2, 2, 2]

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
        # Encoder
        # ------------------------------------------------------------------ #
        channels = [model_channels * m for m in channel_multipliers]
        self.input_conv = nn.Conv2d(in_channels, model_channels, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        in_ch = model_channels
        skip_channels: List[int] = [in_ch]

        for level, out_ch in enumerate(channels):
            for _ in range(num_res_blocks):
                self.down_blocks.append(ResNetBlock(in_ch, out_ch, time_emb_dim, dropout))
                skip_channels.append(out_ch)
                in_ch = out_ch

            if level < len(channels) - 1:
                self.down_samples.append(Downsample(in_ch))
                skip_channels.append(in_ch)
            else:
                self.down_samples.append(nn.Identity())

        # ------------------------------------------------------------------ #
        # Bottleneck (two ResNet blocks, no attention)
        # ------------------------------------------------------------------ #
        mid_ch = channels[-1]
        self.mid_block1 = ResNetBlock(mid_ch, mid_ch, time_emb_dim, dropout)
        self.mid_block2 = ResNetBlock(mid_ch, mid_ch, time_emb_dim, dropout)

        # ------------------------------------------------------------------ #
        # Decoder
        # ------------------------------------------------------------------ #
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for level, out_ch in enumerate(reversed(channels)):
            for _ in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                self.up_blocks.append(ResNetBlock(in_ch + skip_ch, out_ch, time_emb_dim, dropout))
                in_ch = out_ch

            if level < len(channels) - 1:
                self.up_samples.append(Upsample(in_ch))
            else:
                self.up_samples.append(nn.Identity())

        # ------------------------------------------------------------------ #
        # Output
        # ------------------------------------------------------------------ #
        self.out_norm = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.out_conv = nn.Conv2d(in_ch, out_channels, 3, padding=1)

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
                h = self.down_blocks[block_idx](h, t_emb)
                block_idx += 1
                skips.append(h)

            h = self.down_samples[level](h)
            if level < self._num_levels - 1:
                skips.append(h)

        # Bottleneck
        h = self.mid_block1(h, t_emb)
        h = self.mid_block2(h, t_emb)

        # Decoder
        block_idx = 0
        for level in range(self._num_levels):
            for i in range(self._num_res_blocks + 1):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = self.up_blocks[block_idx](h, t_emb)
                block_idx += 1

            h = self.up_samples[level](h)

        return self.out_conv(F.silu(self.out_norm(h)))
