"""
Configuration dataclass for DDIM training and sampling experiments.

Supports three model architectures:
  - "unet"             Standard U-Net with self-attention (best quality)
  - "simple_unet"      Lightweight U-Net without attention (faster)
  - "conditional_unet" Class-conditional U-Net for guided generation
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class TrainingConfig:
    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    dataset: str = "cifar10"          # "cifar10" | "mnist" | "custom"
    data_root: str = "./data"
    image_size: int = 32
    num_channels: int = 3             # 1 for MNIST, 3 for CIFAR-10 / custom
    num_classes: Optional[int] = None # Set >0 for class-conditional training

    # ------------------------------------------------------------------ #
    # Diffusion process
    # ------------------------------------------------------------------ #
    timesteps: int = 1000             # total diffusion steps T
    beta_schedule: str = "cosine"     # "linear" | "cosine"
    beta_start: float = 1e-4          # only used for linear schedule
    beta_end: float = 0.02            # only used for linear schedule

    # ------------------------------------------------------------------ #
    # DDIM sampling
    # ------------------------------------------------------------------ #
    ddim_steps: int = 50              # accelerated reverse steps
    ddim_eta: float = 0.0             # 0 = deterministic, 1 = DDPM-equivalent
    # Classifier-free guidance scale (1.0 = no guidance)
    guidance_scale: float = 1.0

    # ------------------------------------------------------------------ #
    # Model architecture
    # ------------------------------------------------------------------ #
    model_type: str = "unet"          # "unet" | "simple_unet" | "conditional_unet"
    # Channel widths per U-Net resolution level
    model_channels: int = 128
    channel_multipliers: List[int] = field(default_factory=lambda: [1, 2, 2, 2])
    # Resnet blocks per resolution level
    num_res_blocks: int = 2
    # Resolution levels where self-attention is applied (unet / conditional_unet only)
    attention_resolutions: List[int] = field(default_factory=lambda: [16, 8])
    dropout: float = 0.1

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    batch_size: int = 128
    num_epochs: int = 500
    learning_rate: float = 2e-4
    ema_decay: float = 0.9999
    gradient_clip: float = 1.0
    mixed_precision: bool = False

    # ------------------------------------------------------------------ #
    # Logging / checkpointing
    # ------------------------------------------------------------------ #
    log_interval: int = 100           # steps between console logs
    save_interval: int = 10           # epochs between checkpoints
    sample_interval: int = 10         # epochs between sample grids
    num_samples: int = 16             # images per sample grid
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./checkpoints"

    # ------------------------------------------------------------------ #
    # Misc
    # ------------------------------------------------------------------ #
    seed: int = 42
    num_workers: int = 4
    device: str = "cuda"              # "cuda" | "cpu"

    def image_shape(self) -> Tuple[int, int, int]:
        return (self.num_channels, self.image_size, self.image_size)
