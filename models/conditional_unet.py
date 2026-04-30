"""
Class-conditional U-Net score network for guided generation.

Architecture
------------
Extends the standard ``UNet`` with:

1. **Class embedding** – a learnable embedding table that maps integer class
   labels to a vector of the same dimension as the time embedding.  The class
   embedding is *added* to the time embedding so every ResNet block is
   conditioned on both time and class without any structural changes.

2. **Null-label token** – a special embedding at index ``num_classes`` is used
   for *unconditional* passes during classifier-free guidance.  During
   training, a fixed fraction of labels is replaced with the null token
   (``guidance_dropout`` probability).

Classifier-Free Guidance (Ho & Salimans, 2021)
-----------------------------------------------
During sampling, the noise estimate is:

    ε_guided = ε_uncond + w · (ε_cond − ε_uncond)

where *w* is the guidance scale (``guidance_scale`` in :class:`DDIM`).
Setting *w* = 1 collapses to a pure conditional prediction.

Reference
---------
Ho & Salimans, "Classifier-Free Diffusion Guidance", NeurIPS 2021 Workshop.
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import (
    SinusoidalTimeEmbedding,
    ResNetBlock,
    SelfAttentionBlock,
    Downsample,
    Upsample,
    _num_groups,
)


class ConditionalUNet(nn.Module):
    """Class-conditional U-Net with classifier-free guidance support.

    Parameters
    ----------
    num_classes : int
        Number of semantic classes.  A null-label token is added at index
        ``num_classes`` for unconditional passes.
    in_channels : int
        Number of input image channels.
    model_channels : int
        Base channel width.
    out_channels : int
        Number of output channels.
    channel_multipliers : list of int
        Width multiplier at each resolution level.
    num_res_blocks : int
        Number of ResNet blocks per resolution level.
    attention_resolutions : list of int
        Spatial resolutions at which self-attention is applied.
    dropout : float
        Dropout probability.
    image_size : int
        Spatial size of the input image.
    guidance_dropout : float
        Probability of replacing a class label with the null token *during
        training* (enables classifier-free guidance at inference time).
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        model_channels: int = 128,
        out_channels: int = 3,
        channel_multipliers: Optional[List[int]] = None,
        num_res_blocks: int = 2,
        attention_resolutions: Optional[List[int]] = None,
        dropout: float = 0.1,
        image_size: int = 32,
        guidance_dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if channel_multipliers is None:
            channel_multipliers = [1, 2, 2, 2]
        if attention_resolutions is None:
            attention_resolutions = [16, 8]

        self.num_classes = num_classes
        self.guidance_dropout = guidance_dropout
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
        # Class embedding  (num_classes + 1 for null-label)
        # ------------------------------------------------------------------ #
        self.class_embedding = nn.Sequential(
            nn.Embedding(num_classes + 1, time_emb_dim),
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
        current_res = image_size
        skip_channels: List[int] = [in_ch]

        for level, out_ch in enumerate(channels):
            use_attn = current_res in attention_resolutions
            for _ in range(num_res_blocks):
                block = ResNetBlock(in_ch, out_ch, time_emb_dim, dropout)
                self.down_blocks.append(block)
                self.down_blocks.append(
                    SelfAttentionBlock(out_ch) if use_attn else nn.Identity()
                )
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
        # Decoder
        # ------------------------------------------------------------------ #
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        current_res = image_size // (2 ** (len(channels) - 1))

        for level, out_ch in enumerate(reversed(channels)):
            use_attn = current_res in attention_resolutions
            for _ in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                self.up_blocks.append(
                    ResNetBlock(in_ch + skip_ch, out_ch, time_emb_dim, dropout)
                )
                self.up_blocks.append(
                    SelfAttentionBlock(out_ch) if use_attn else nn.Identity()
                )
                in_ch = out_ch

            if level < len(channels) - 1:
                self.up_samples.append(Upsample(in_ch))
                current_res *= 2
            else:
                self.up_samples.append(nn.Identity())

        # ------------------------------------------------------------------ #
        # Output
        # ------------------------------------------------------------------ #
        self.out_norm = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.out_conv = nn.Conv2d(in_ch, out_channels, 3, padding=1)

        self._num_levels = len(channels)
        self._num_res_blocks = num_res_blocks

    # ---------------------------------------------------------------------- #
    # Forward
    # ---------------------------------------------------------------------- #

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        class_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor [B, C, H, W]
            Noisy image at step t.
        t : Tensor [B]
            Integer diffusion time steps.
        class_labels : Tensor [B], optional
            Integer class indices in [0, num_classes).  If ``None``, the null
            label is used for all samples (unconditional prediction).

        Returns
        -------
        Tensor [B, C, H, W]
            Predicted noise ε_θ(x_t, t, y).
        """
        B = x.shape[0]
        device = x.device

        # --- Build combined time + class conditioning embedding ------------ #
        t_emb = self.time_embedding(t)

        if class_labels is None:
            class_labels = torch.full((B,), self.num_classes, dtype=torch.long,
                                      device=device)
        elif self.training and self.guidance_dropout > 0:
            # Randomly drop labels during training for CFG
            mask = torch.rand(B, device=device) < self.guidance_dropout
            class_labels = class_labels.clone()
            class_labels[mask] = self.num_classes

        c_emb = self.class_embedding(class_labels)
        cond_emb = t_emb + c_emb          # combined conditioning signal

        # --- Encoder ------------------------------------------------------- #
        h = self.input_conv(x)
        skips = [h]
        block_idx = 0

        for level in range(self._num_levels):
            for _ in range(self._num_res_blocks):
                res_block = self.down_blocks[block_idx]
                attn_block = self.down_blocks[block_idx + 1]
                block_idx += 2

                h = res_block(h, cond_emb)
                if not isinstance(attn_block, nn.Identity):
                    h = attn_block(h)
                skips.append(h)

            h = self.down_samples[level](h)
            if level < self._num_levels - 1:
                skips.append(h)

        # --- Bottleneck ---------------------------------------------------- #
        h = self.mid_block1(h, cond_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond_emb)

        # --- Decoder ------------------------------------------------------- #
        block_idx = 0
        for level in range(self._num_levels):
            for _ in range(self._num_res_blocks + 1):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                res_block = self.up_blocks[block_idx]
                attn_block = self.up_blocks[block_idx + 1]
                block_idx += 2

                h = res_block(h, cond_emb)
                if not isinstance(attn_block, nn.Identity):
                    h = attn_block(h)

            h = self.up_samples[level](h)

        return self.out_conv(F.silu(self.out_norm(h)))
