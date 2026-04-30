"""
Inference / sampling script for trained DDIM models.

Usage examples
--------------
# Generate 16 samples (deterministic DDIM, 50 steps):
    python sample.py --checkpoint checkpoints/epoch_0500.pt \\
                     --model_type unet --num_samples 16

# Stochastic DDPM-like sampling (eta=1):
    python sample.py --checkpoint checkpoints/epoch_0500.pt \\
                     --ddim_eta 1.0 --ddim_steps 1000

# Conditional sampling with classifier-free guidance:
    python sample.py --checkpoint checkpoints/epoch_0500.pt \\
                     --model_type conditional_unet --num_classes 10 \\
                     --class_label 3 --guidance_scale 5.0

# Speed comparison across eta values:
    python sample.py --checkpoint checkpoints/epoch_0500.pt \\
                     --sweep_eta 0.0 0.5 1.0 --num_samples 4
"""

import argparse
import os
from pathlib import Path
from typing import Optional

import torch

from config import TrainingConfig
from ddim import DDIM
from models import build_model
from utils import load_checkpoint, save_image_grid, set_seed


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sample from a trained DDIM model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the .pt checkpoint file")

    # Model architecture (must match the trained model)
    parser.add_argument("--model_type", default="unet",
                        choices=["unet", "simple_unet", "conditional_unet"])
    parser.add_argument("--num_channels", type=int, default=3)
    parser.add_argument("--image_size", type=int, default=32)
    parser.add_argument("--model_channels", type=int, default=128)
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--num_classes", type=int, default=None)

    # Diffusion
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_schedule", default="cosine",
                        choices=["linear", "cosine"])

    # Sampling
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--class_label", type=int, default=None,
                        help="Single class to generate (conditional only)")
    parser.add_argument("--num_samples", type=int, default=16)

    # Eta sweep (overrides ddim_eta)
    parser.add_argument("--sweep_eta", type=float, nargs="+", default=None,
                        help="Generate samples for multiple eta values")

    # Output
    parser.add_argument("--output_dir", default="./outputs/samples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")

    return parser.parse_args()


@torch.no_grad()
def generate(
    model,
    diffusion: DDIM,
    cfg: TrainingConfig,
    ddim_steps: int,
    eta: float,
    num_samples: int,
    class_label: Optional[int],
    guidance_scale: float,
    device: torch.device,
    output_path: str,
) -> None:
    model.eval()
    shape = (num_samples, cfg.num_channels, cfg.image_size, cfg.image_size)

    class_labels = None
    if cfg.num_classes and cfg.num_classes > 0:
        if class_label is not None:
            class_labels = torch.full((num_samples,), class_label,
                                      dtype=torch.long, device=device)
        else:
            # Cycle through all classes
            class_labels = (torch.arange(num_samples, device=device)
                            % cfg.num_classes)

    samples = diffusion.ddim_sample(
        model=model,
        shape=shape,
        ddim_steps=ddim_steps,
        eta=eta,
        class_labels=class_labels,
        guidance_scale=guidance_scale,
        device=device,
        progress=True,
    )

    save_image_grid(samples, output_path)
    print(f"Saved {num_samples} samples → {output_path}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(
        args.device if torch.cuda.is_available() and args.device == "cuda"
        else "cpu"
    )
    print(f"Device: {device}")

    # Build config (mirrors the architecture used at training time)
    cfg = TrainingConfig(
        model_type=args.model_type,
        num_channels=args.num_channels,
        image_size=args.image_size,
        model_channels=args.model_channels,
        num_res_blocks=args.num_res_blocks,
        dropout=args.dropout,
        num_classes=args.num_classes,
        timesteps=args.timesteps,
        beta_schedule=args.beta_schedule,
    )

    model = build_model(cfg).to(device)
    load_checkpoint(args.checkpoint, model, device=str(device))
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")

    diffusion = DDIM(
        timesteps=cfg.timesteps,
        beta_schedule=cfg.beta_schedule,
        device=str(device),
    )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    eta_values = args.sweep_eta if args.sweep_eta else [args.ddim_eta]

    for eta in eta_values:
        stem = (f"{args.model_type}_eta{eta:.2f}_steps{args.ddim_steps}"
                f"_gs{args.guidance_scale:.1f}")
        out_path = os.path.join(args.output_dir, f"{stem}.png")
        print(f"\n--- eta={eta} | steps={args.ddim_steps} "
              f"| guidance={args.guidance_scale} ---")
        generate(
            model=model,
            diffusion=diffusion,
            cfg=cfg,
            ddim_steps=args.ddim_steps,
            eta=eta,
            num_samples=args.num_samples,
            class_label=args.class_label,
            guidance_scale=args.guidance_scale,
            device=device,
            output_path=out_path,
        )


if __name__ == "__main__":
    main()
