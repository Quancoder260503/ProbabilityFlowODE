"""
Training script for DDIM score networks.

Usage examples
--------------
# Train a standard U-Net on CIFAR-10 (default settings):
    python train.py

# Train a lightweight U-Net without attention:
    python train.py --model_type simple_unet --model_channels 64

# Train a class-conditional U-Net with CFG:
    python train.py --model_type conditional_unet --num_classes 10 \\
                    --guidance_scale 3.0

# Resume from a checkpoint:
    python train.py --resume checkpoints/epoch_050.pt
"""

import argparse
import os
from pathlib import Path
from typing import Optional

import torch
import torch.optim as optim
from tqdm import tqdm

from config import TrainingConfig
from ddim import DDIM
from dataset import get_dataloaders
from models import build_model
from utils import EMA, save_checkpoint, save_image_grid, set_seed


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(
        description="Train a DDIM score network",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset
    parser.add_argument("--dataset", default="cifar10",
                        choices=["cifar10", "mnist", "custom"])
    parser.add_argument("--data_root", default="./data")
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--num_channels", type=int, default=3)
    parser.add_argument("--num_classes", type=int, default=None)

    # Diffusion
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_schedule", default="cosine",
                        choices=["linear", "cosine"])

    # Model
    parser.add_argument("--model_type", default="unet",
                        choices=["unet", "simple_unet", "conditional_unet"])
    parser.add_argument("--model_channels", type=int, default=128)
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)

    # Training
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_epochs", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--gradient_clip", type=float, default=1.0)
    parser.add_argument("--mixed_precision", action="store_true")

    # Logging
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument("--sample_interval", type=int, default=10)
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--checkpoint_dir", default="./checkpoints")

    # Sampling
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--guidance_scale", type=float, default=1.0)

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")

    args = parser.parse_args()

    cfg = TrainingConfig()
    for key, val in vars(args).items():
        if hasattr(cfg, key) and val is not None:
            setattr(cfg, key, val)

    return cfg, args.resume


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(cfg: TrainingConfig, resume: Optional[str] = None) -> None:
    set_seed(cfg.seed)

    device = torch.device(
        cfg.device if torch.cuda.is_available() and cfg.device == "cuda"
        else "cpu"
    )
    print(f"Using device: {device}")

    # ---------------------------------------------------------------------- #
    # Data
    # ---------------------------------------------------------------------- #
    train_loader, _ = get_dataloaders(
        dataset=cfg.dataset,
        data_root=cfg.data_root,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    print(f"Train set: {len(train_loader.dataset):,} samples, "
          f"{len(train_loader):,} batches per epoch")

    # ---------------------------------------------------------------------- #
    # Model + optimiser
    # ---------------------------------------------------------------------- #
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {cfg.model_type}  |  Parameters: {n_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                            weight_decay=1e-4)
    ema = EMA(model, decay=cfg.ema_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.mixed_precision)

    # ---------------------------------------------------------------------- #
    # Diffusion process
    # ---------------------------------------------------------------------- #
    diffusion = DDIM(
        timesteps=cfg.timesteps,
        beta_schedule=cfg.beta_schedule,
        device=str(device),
    )

    # ---------------------------------------------------------------------- #
    # Optionally resume
    # ---------------------------------------------------------------------- #
    start_epoch = 0
    global_step = 0
    if resume and os.path.isfile(resume):
        from utils import load_checkpoint
        ckpt = load_checkpoint(resume, model, optimizer, ema, device=str(device))
        start_epoch = ckpt.get("epoch", 0) + 1
        global_step = ckpt.get("step", 0)
        print(f"Resumed from {resume}  (epoch {start_epoch})")

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------- #
    # Training loop
    # ---------------------------------------------------------------------- #
    for epoch in range(start_epoch, cfg.num_epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.num_epochs}")

        for batch_idx, batch in enumerate(pbar):
            images, labels = batch
            images = images.to(device)

            # Sample random time steps
            t = torch.randint(0, cfg.timesteps, (images.size(0),), device=device)

            class_labels = None
            if cfg.num_classes and cfg.num_classes > 0:
                class_labels = labels.to(device)

            # Compute loss
            with torch.cuda.amp.autocast(enabled=cfg.mixed_precision):
                loss = diffusion.p_losses(
                    model, images, t, class_labels=class_labels
                )

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           cfg.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            epoch_loss += loss.item()
            global_step += 1

            if global_step % cfg.log_interval == 0:
                avg = epoch_loss / (batch_idx + 1)
                pbar.set_postfix(loss=f"{avg:.4f}")

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch + 1}  |  avg loss: {avg_loss:.4f}")

        # ------------------------------------------------------------------ #
        # Periodic sampling
        # ------------------------------------------------------------------ #
        if (epoch + 1) % cfg.sample_interval == 0:
            _generate_samples(
                model, ema, diffusion, cfg, device, epoch + 1
            )

        # ------------------------------------------------------------------ #
        # Checkpoint
        # ------------------------------------------------------------------ #
        if (epoch + 1) % cfg.save_interval == 0:
            ckpt_path = os.path.join(
                cfg.checkpoint_dir, f"epoch_{epoch + 1:04d}.pt"
            )
            save_checkpoint(
                ckpt_path, model, optimizer, ema,
                epoch=epoch + 1, step=global_step, loss=avg_loss,
            )
            print(f"Checkpoint saved: {ckpt_path}")


# ---------------------------------------------------------------------------
# Sampling helper
# ---------------------------------------------------------------------------

def _generate_samples(
    model, ema, diffusion: DDIM, cfg: TrainingConfig,
    device: torch.device, epoch: int,
) -> None:
    """Generate and save a grid of samples using EMA weights."""
    ema.apply_shadow(model)
    model.eval()

    shape = (cfg.num_samples, cfg.num_channels,
             cfg.image_size, cfg.image_size)

    class_labels = None
    if cfg.num_classes and cfg.num_classes > 0:
        # Cycle through class labels
        class_labels = torch.arange(cfg.num_samples, device=device) % cfg.num_classes

    with torch.no_grad():
        samples = diffusion.ddim_sample(
            model=model,
            shape=shape,
            ddim_steps=cfg.ddim_steps,
            eta=cfg.ddim_eta,
            class_labels=class_labels,
            guidance_scale=cfg.guidance_scale,
            device=device,
            progress=False,
        )

    out_path = os.path.join(cfg.output_dir, f"samples_epoch_{epoch:04d}.png")
    save_image_grid(samples, out_path)
    print(f"Samples saved: {out_path}")

    ema.restore(model)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cfg, resume = parse_args()
    train(cfg, resume=resume)
