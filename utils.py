"""
Utility helpers for DDIM training.

Contents
--------
* :class:`EMA`         – Exponential Moving Average of model weights.
* :func:`save_image_grid` – Save a grid of generated images to disk.
* :func:`save_checkpoint`  – Persist model + optimiser state.
* :func:`load_checkpoint`  – Restore model + optimiser state.
* :func:`set_seed`         – Global random seed.
"""

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Exponential Moving Average
# ---------------------------------------------------------------------------

class EMA:
    """Maintains a shadow copy of model parameters updated via EMA.

    Usage::

        ema = EMA(model, decay=0.9999)
        ...
        for batch in loader:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema.update(model)

        # Switch model weights to EMA for evaluation / sampling
        ema.apply_shadow(model)
        samples = diffusion.ddim_sample(model, ...)
        ema.restore(model)
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}

        # Initialise shadow weights from the current model
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow weights after each optimiser step."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = (
                    self.decay * self.shadow[name]
                    + (1.0 - self.decay) * param.data
                )

    def apply_shadow(self, model: nn.Module) -> None:
        """Replace model weights with EMA shadow weights (save originals)."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module) -> None:
        """Restore original (non-EMA) model weights."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()

    def state_dict(self) -> Dict[str, Any]:
        return {"shadow": self.shadow, "decay": self.decay}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.shadow = state["shadow"]
        self.decay = state["decay"]


# ---------------------------------------------------------------------------
# Image grid saving
# ---------------------------------------------------------------------------

def save_image_grid(
    images: torch.Tensor,
    path: str,
    nrow: int = 4,
    value_range: tuple = (-1, 1),
) -> None:
    """Save a batch of images as a grid PNG file.

    Parameters
    ----------
    images : Tensor [B, C, H, W]
        Images in the range specified by ``value_range``.
    path : str
        Output file path (parent directory is created if needed).
    nrow : int
        Number of images per row in the grid.
    value_range : tuple
        (min, max) range of pixel values; used to normalise to [0, 1].
    """
    try:
        from torchvision.utils import save_image
    except ImportError as exc:
        raise ImportError(
            "torchvision is required for save_image_grid."
        ) from exc

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lo, hi = value_range
    images = (images.clamp(lo, hi) - lo) / (hi - lo)
    save_image(images, path, nrow=nrow)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: Optional[EMA],
    epoch: int,
    step: int,
    loss: float,
) -> None:
    """Save training state to disk.

    Parameters
    ----------
    path : str
        File path for the checkpoint (e.g. ``checkpoints/epoch_010.pt``).
    model, optimizer : nn.Module, Optimizer
        Objects whose state dicts are serialised.
    ema : EMA or None
        Shadow weight tracker.
    epoch, step : int
        Current epoch and global step.
    loss : float
        Most recent training loss.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "step": step,
        "loss": loss,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    if ema is not None:
        payload["ema"] = ema.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    ema: Optional[EMA] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint saved by :func:`save_checkpoint`.

    Returns the full checkpoint dict so callers can retrieve ``epoch``,
    ``step``, and ``loss``.
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if ema is not None and "ema" in checkpoint:
        ema.load_state_dict(checkpoint["ema"])
    return checkpoint


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set global random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
