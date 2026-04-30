"""
Dataset utilities for DDIM experiments.

Supported datasets
------------------
* ``"mnist"``  – grayscale 28×28 hand-written digits (1 channel).
* ``"cifar10"`` – colour 32×32 natural images (3 channels).
* ``"custom"``  – any folder of images readable by ``torchvision.datasets.ImageFolder``.
"""

from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as T


def _mnist_transforms(image_size: int) -> T.Compose:
    return T.Compose([
        T.Resize(image_size),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),   # scale to [-1, 1]
    ])


def _rgb_transforms(image_size: int, augment: bool = True) -> T.Compose:
    transforms = []
    if augment:
        transforms += [T.RandomHorizontalFlip()]
    transforms += [
        T.Resize(image_size),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),   # scale to [-1, 1]
    ]
    return T.Compose(transforms)


def get_dataset(
    dataset: str,
    data_root: str,
    image_size: int,
    train: bool = True,
    augment: bool = True,
):
    """Return a PyTorch dataset for the specified split.

    Parameters
    ----------
    dataset : str
        One of ``"mnist"``, ``"cifar10"``, or ``"custom"``.
    data_root : str
        Root directory to store / read the data from.
    image_size : int
        Spatial size to resize images to.
    train : bool
        Whether to load the training split (ignored for ``"custom"``).
    augment : bool
        Apply random horizontal flip (only for RGB datasets).

    Returns
    -------
    torch.utils.data.Dataset
    """
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)

    if dataset == "mnist":
        return torchvision.datasets.MNIST(
            root=str(root),
            train=train,
            download=True,
            transform=_mnist_transforms(image_size),
        )
    elif dataset == "cifar10":
        return torchvision.datasets.CIFAR10(
            root=str(root),
            train=train,
            download=True,
            transform=_rgb_transforms(image_size, augment=augment and train),
        )
    elif dataset == "custom":
        return torchvision.datasets.ImageFolder(
            root=str(root),
            transform=_rgb_transforms(image_size, augment=augment),
        )
    else:
        raise ValueError(
            f"Unknown dataset: {dataset!r}. "
            "Choose from 'mnist', 'cifar10', or 'custom'."
        )


def get_dataloaders(
    dataset: str,
    data_root: str,
    image_size: int,
    batch_size: int,
    num_workers: int = 4,
    val_fraction: float = 0.0,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Build training (and optional validation) data loaders.

    Parameters
    ----------
    dataset : str
        Dataset identifier.
    data_root : str
        Root data directory.
    image_size : int
        Resize target.
    batch_size : int
        Mini-batch size.
    num_workers : int
        Parallel data-loading workers.
    val_fraction : float
        Fraction of the training set to hold out for validation
        (0.0 = no validation loader).

    Returns
    -------
    (train_loader, val_loader)
        ``val_loader`` is ``None`` when ``val_fraction == 0``.
    """
    train_ds = get_dataset(dataset, data_root, image_size, train=True)

    val_loader = None
    if val_fraction > 0:
        n_val = int(len(train_ds) * val_fraction)
        n_train = len(train_ds) - n_val
        train_ds, val_ds = random_split(
            train_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=True,
        )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    return train_loader, val_loader
