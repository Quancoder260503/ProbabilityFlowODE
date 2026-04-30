"""Model registry for DDIM score networks."""

from .unet import UNet
from .simple_unet import SimpleUNet
from .conditional_unet import ConditionalUNet

__all__ = ["UNet", "SimpleUNet", "ConditionalUNet", "build_model"]


def build_model(config) -> __import__("torch").nn.Module:
    """Instantiate the correct score network from a :class:`TrainingConfig`.

    Supported values for ``config.model_type``:

    * ``"unet"``              – standard U-Net with self-attention
    * ``"simple_unet"``       – lightweight U-Net without attention
    * ``"conditional_unet"``  – class-conditional U-Net
    """
    model_type = config.model_type.lower()

    common_kwargs = dict(
        in_channels=config.num_channels,
        model_channels=config.model_channels,
        out_channels=config.num_channels,
        channel_multipliers=config.channel_multipliers,
        num_res_blocks=config.num_res_blocks,
        dropout=config.dropout,
    )

    if model_type == "unet":
        return UNet(
            attention_resolutions=config.attention_resolutions,
            image_size=config.image_size,
            **common_kwargs,
        )
    elif model_type == "simple_unet":
        return SimpleUNet(**common_kwargs)
    elif model_type == "conditional_unet":
        if config.num_classes is None or config.num_classes <= 0:
            raise ValueError(
                "conditional_unet requires config.num_classes > 0"
            )
        return ConditionalUNet(
            num_classes=config.num_classes,
            attention_resolutions=config.attention_resolutions,
            image_size=config.image_size,
            **common_kwargs,
        )
    else:
        raise ValueError(
            f"Unknown model_type: {model_type!r}. "
            "Choose from 'unet', 'simple_unet', 'conditional_unet'."
        )
