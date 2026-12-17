import os
import torch
import torchvision.transforms as transforms
from torch.utils.data import ConcatDataset, Subset
from torchvision.datasets import MNIST, CIFAR10, CIFAR100, LSUN, Flowers102, CelebA, ImageFolder 

datasets_dict = { 
  "MNIST" : (1, True), 
  "CIFAR10" : (3, True), 
  "CIFAR100" : (3, True), 
  "LSUN" : (3, False), 
  "Flowers102" : (3, True), 
  "CelebA" : (3, True),  
  "ImageFolder" : (3, False)
}

def make_transforms(image_size, num_channels, random_flip = False, center_crop = None):
  base = []
  if center_crop is not None:
    base.append(transforms.CenterCrop(center_crop))
  base.append(transforms.Resize(image_size))  
  base.append(transforms.CenterCrop(image_size)) 
  if random_flip:
    base.append(transforms.RandomHorizontalFlip(p = 0.5))
  base.append(transforms.ToTensor())
  base.append(transforms.Normalize(mean = [0.5] * num_channels, std = [0.5] * num_channels)) # [0, 1] -> [-1, 1]
  return transforms.Compose(base)


def get_inverse_data_transform():
  """
  [-1, 1] tensor -> PIL image, clamped so values slightly outside the range don't wrap around in uint8.
  """
  return transforms.Compose([transforms.Lambda(lambda x : ((x + 1.0) / 2.0).clamp(0.0, 1.0)), transforms.ToPILImage()])


def check_download(root, download, dataset_name):
  can_download = datasets_dict[dataset_name][1]
  if os.path.isdir(root) and os.listdir(root):
    return False
  if download and can_download:
    return True
  reason = "download is disabled (--download false)" if can_download else "it has to be downloaded manually"
  raise RuntimeError(f"{dataset_name} dataset directory '{root}' is missing or empty and {reason}.")


def get_dataset(
  dataset_name, 
  path, 
  image_size, 
  random_flip = False, 
  download = True, 
  lsun_category = "church_outdoor", 
  test_fraction = 0.05
):
  """
  :param dataset_name : one of datasets_dict
  :param path : project folder, datasets live in path/datasets/<name>
  :param lsun_category : LSUN scene, e.g. "church_outdoor", "bedroom"
  :param test_fraction : held-out fraction for ImageFolder datasets (which have no official test split)
  :return : (train_dataset, test_dataset, num_channels)
  """
  if dataset_name not in datasets_dict:
    raise NotImplementedError(f"unsupported dataset: {dataset_name}, choose from {list(datasets_dict)}")
  num_channels = datasets_dict[dataset_name][0]
  root = os.path.join(path, "datasets", dataset_name.lower())
  train_transform = make_transforms(image_size, num_channels, random_flip)
  test_transform = make_transforms(image_size, num_channels)

  if dataset_name in ("MNIST", "CIFAR10", "CIFAR100"):
    DatasetClass = {"MNIST" : MNIST, "CIFAR10" : CIFAR10, "CIFAR100" : CIFAR100}[dataset_name]
    download_dataset = check_download(root, download, dataset_name)
    train_dataset = DatasetClass(
      root = root, 
      train = True, 
      download = download_dataset, 
      transform = train_transform
    )
    test_dataset = DatasetClass(
      root = root, 
      train = False, 
      download = download_dataset, 
      transform = test_transform
    )

  elif dataset_name == "LSUN":
    check_download(root, False, dataset_name)
    train_dataset = LSUN(
      root = root, 
      classes = [f"{lsun_category}_train"], 
      transform = train_transform
    )
    test_dataset = LSUN(
      root = root, 
      classes = [f"{lsun_category}_val"], 
      transform = test_transform
    )

  elif dataset_name == "Flowers102":
    download_dataset = check_download(root, download, dataset_name)
    train_dataset = ConcatDataset([
      Flowers102(
        root = root, 
        split = "train", 
        download = download_dataset, 
        transform = train_transform
      ),
      Flowers102(
        root = root, 
        split = "val", 
        download = False, 
        transform = train_transform
      ),
    ])
    test_dataset = Flowers102(root = root, split = "test", download = False, transform = test_transform)

  elif dataset_name == "CelebA":
    download_dataset = check_download(root, download, dataset_name)
    train_dataset = CelebA(
      root = root, 
      split = "train", 
      target_type = "attr", 
      download = download_dataset,
      transform = make_transforms(image_size, num_channels, random_flip, center_crop = 140)
    )
    test_dataset = CelebA(
      root = root, 
      split = "test", 
      target_type = "attr", 
      download = False,
      transform = make_transforms(image_size, num_channels, center_crop = 140)
    )

  elif dataset_name == "ImageFolder":
    check_download(root, False, dataset_name)
    full_train = ImageFolder(root = root, transform = train_transform)
    full_test = ImageFolder(root = root, transform = test_transform)
    ## fixed random split so the held-out images are the same every run
    permutation = torch.randperm(len(full_train), generator = torch.Generator().manual_seed(0)).tolist()
    num_test = max(1, int(test_fraction * len(full_train)))
    train_dataset = Subset(full_train, permutation[num_test:])
    test_dataset = Subset(full_test, permutation[:num_test])

  return train_dataset, test_dataset, num_channels