# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/
#
# Modified by Minh (2026) : restyled to match Unet.py, runs as a single process (no torchrun /
# torch.distributed), removed the dnnlib, torch_utils and training dependencies (own image folder / zip
# dataset and URL cache), click replaced by argparse, and added fid_from_images to score a tensor of
# samples directly. The image selection and the statistics are computed as in the original.
# Original source : fid.py in https://github.com/NVlabs/edm
# This modified file is distributed under the same CC BY-NC-SA 4.0 license (non-commercial use only).

import os
import io
import zipfile
import pickle
import hashlib
import argparse
import urllib.request
import numpy as np
import scipy.linalg
import torch
from PIL import Image
from tqdm import tqdm

'''
=====================================
Frechet Inception Distance as computed in EDM

  [1] T. Karras, M. Aittala, T. Aila, S. Laine.
      Elucidating the Design Space of Diffusion-Based Generative Models. NeurIPS 2022.
      https://arxiv.org/abs/2206.00364 , code : https://github.com/NVlabs/edm
  [2] M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter.
      GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium. NeurIPS 2017.
      https://arxiv.org/abs/1706.08500 (FID)
  [3] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna.
      Rethinking the Inception Architecture for Computer Vision. CVPR 2016.
      https://arxiv.org/abs/1512.00567 (Inception-v3)

  Usage :
    # FID of a folder (or zip) of generated images against the official CIFAR-10 reference statistics
    python EDMFid.py calc --images fid-tmp --ref https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/cifar10-32x32.npz

    # Reference statistics of a dataset
    python EDMFid.py ref --data datasets/my-dataset.zip --dest fid-refs/my-dataset.npz
=====================================
'''

# Inception-v3, a direct PyTorch translation of http://download.tensorflow.org/models/image/imagenet/inception-2015-12-05.tgz
# The TorchScript version loads with torch.jit.load only. The .pkl is the one EDM uses, it needs dnnlib and torch_utils
# (the EDM repo on the PYTHONPATH) to unpickle. Both hold the same network.
DETECTOR_URL_JIT = 'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt'
DETECTOR_URL_PKL = 'https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl'
FEATURE_DIM = 2048
CACHE_DIR = os.path.join(os.path.expanduser('~'), '.cache', 'edm_fid')


'''
=====================================
Files, URLs and images
=====================================
'''


def open_url(path_or_url, cache = True):
  """
  Open a local file, or download a URL once into CACHE_DIR and open the cached copy.
  :param path_or_url : local path or http(s) URL
  :param cache : keep the downloaded file in CACHE_DIR
  :return : binary file object
  """
  if not path_or_url.startswith(('http://', 'https://')):
    return open(path_or_url, 'rb')
  url_hash = hashlib.md5(path_or_url.encode('utf-8')).hexdigest()
  cache_path = os.path.join(CACHE_DIR, url_hash + '_' + os.path.basename(path_or_url))
  if cache and os.path.isfile(cache_path):
    return open(cache_path, 'rb')
  print(f'Downloading {path_or_url} ...')
  with urllib.request.urlopen(path_or_url) as response:
    data = response.read()
  if cache:
    os.makedirs(CACHE_DIR, exist_ok = True)
    tmp_path = cache_path + '.tmp'
    with open(tmp_path, 'wb') as f:
      f.write(data)
    os.replace(tmp_path, cache_path)
  return io.BytesIO(data)


def load_detector(device, use_pkl = False):
  """
  :param device : device of the detector
  :param use_pkl : load EDM's .pkl (needs the EDM repo on the PYTHONPATH) instead of the TorchScript file
  :return : detector, called as detector(uint8 images (B, 3, H, W), return_features = True) -> (B, 2048)
  """
  print('Loading Inception-v3 model ...')
  if use_pkl:
    with open_url(DETECTOR_URL_PKL) as f:
      detector = pickle.load(f)
  else:
    with open_url(DETECTOR_URL_JIT) as f:
      detector = torch.jit.load(f, map_location = 'cpu')
  return detector.eval().to(device)


class ImageFolderDataset(torch.utils.data.Dataset):
  # Images of a folder (searched recursively) or a zip, as uint8 CHW tensors. Same file order and
  # max_size selection as training.dataset.ImageFolderDataset in EDM, so the same images are picked.
  def __init__(self, path, max_size = None, random_seed = 0):
    self.path = path
    self.zip = None
    if os.path.isdir(path):
      self.type = 'dir'
      all_fnames = {os.path.relpath(os.path.join(root, fname), start = path) for root, _dirs, files in os.walk(path) for fname in files}
    elif path.lower().endswith('.zip'):
      self.type = 'zip'
      all_fnames = set(self.get_zipfile().namelist())
    else:
      raise IOError('Path must point to a directory or zip')

    Image.init()
    self.fnames = sorted(fname for fname in all_fnames if os.path.splitext(fname)[1].lower() in Image.EXTENSION)
    if len(self.fnames) == 0:
      raise IOError('No image files found in the specified path')

    # Apply max_size
    self.raw_idx = np.arange(len(self.fnames), dtype = np.int64)
    if max_size is not None and self.raw_idx.size > max_size:
      np.random.RandomState(random_seed % (1 << 31)).shuffle(self.raw_idx)
      self.raw_idx = np.sort(self.raw_idx[:max_size])

  def get_zipfile(self):
    if self.zip is None:
      self.zip = zipfile.ZipFile(self.path)
    return self.zip

  def open_file(self, fname):
    if self.type == 'dir':
      return open(os.path.join(self.path, fname), 'rb')
    return self.get_zipfile().open(fname, 'r')

  def __getstate__(self):
    # zip handles can not be sent to DataLoader workers, each worker reopens it
    return dict(self.__dict__, zip = None)

  def __len__(self):
    return self.raw_idx.size

  def __getitem__(self, idx):
    with self.open_file(self.fnames[self.raw_idx[idx]]) as f:
      image = np.array(Image.open(f))
    if image.ndim == 2:
      image = image[:, :, None] # HW -> HWC
    return torch.from_numpy(image.transpose(2, 0, 1).copy()) # HWC -> CHW, uint8


'''
=====================================
Statistics and FID
=====================================
'''


@torch.no_grad()
def inception_stats_from_batches(detector, batches, device, num_images = None):
  """
  Mean and covariance of the Inception features.
  :param detector : from load_detector
  :param batches : iterable of uint8 tensors of shape (B, C, H, W) in [0, 255], C = 1 or 3
  :param device : device of the detector
  :param num_images : total number of images, for the progress bar only
  :return : mu (2048,), sigma (2048, 2048), as float64 numpy arrays
  """
  mu = torch.zeros([FEATURE_DIM], dtype = torch.float64, device = device)
  sigma = torch.zeros([FEATURE_DIM, FEATURE_DIM], dtype = torch.float64, device = device)
  count = 0
  for images in tqdm(batches, unit = 'batch'):
    if images.shape[0] == 0:
      continue
    if images.shape[1] == 1:
      images = images.repeat([1, 3, 1, 1])
    features = detector(images.to(device), return_features = True).to(torch.float64) # (B, 2048)
    mu += features.sum(0)
    sigma += features.T @ features
    count += images.shape[0]

  assert count >= 2, f'Found {count} images, but need at least 2 to compute statistics'
  mu /= count
  sigma -= torch.outer(mu, mu) * count
  sigma /= count - 1
  return mu.cpu().numpy(), sigma.cpu().numpy()


def calculate_inception_stats(image_path, num_expected = None, seed = 0, max_batch_size = 64, num_workers = 3, \
  prefetch_factor = 2, device = torch.device('cuda'), detector = None):
  """
  Inception statistics of a folder or zip of images.
  :param image_path : folder or zip
  :param num_expected : use this many images (picked at random with seed), None = all
  :return : mu, sigma
  """
  if detector is None:
    detector = load_detector(device)

  print(f'Loading images from "{image_path}" ...')
  dataset = ImageFolderDataset(path = image_path, max_size = num_expected, random_seed = seed)
  if num_expected is not None and len(dataset) < num_expected:
    raise ValueError(f'Found {len(dataset)} images, but expected at least {num_expected}')
  if len(dataset) < 2:
    raise ValueError(f'Found {len(dataset)} images, but need at least 2 to compute statistics')

  loader = torch.utils.data.DataLoader(
    dataset,
    batch_size = max_batch_size,
    shuffle = False,
    num_workers = num_workers,
    prefetch_factor = prefetch_factor if num_workers > 0 else None,
  )
  print(f'Calculating statistics for {len(dataset)} images ...')
  return inception_stats_from_batches(detector, loader, device, num_images = len(dataset))


def calculate_fid_from_inception_stats(mu, sigma, mu_ref, sigma_ref):
  """
  FID = |mu - mu_ref|^2 + Tr(sigma + sigma_ref - 2 (sigma sigma_ref)^(1/2))
  """
  m = np.square(mu - mu_ref).sum()
  try:
    s, _ = scipy.linalg.sqrtm(np.dot(sigma, sigma_ref), disp = False)
  except TypeError: # FIX: recent scipy removed the disp argument
    s = scipy.linalg.sqrtm(np.dot(sigma, sigma_ref))
  fid = m + np.trace(sigma + sigma_ref - s * 2)
  return float(np.real(fid))


def load_ref_stats(ref_path):
  """
  :param ref_path : .npz path or URL with keys mu and sigma
  :return : dict with mu and sigma
  """
  with open_url(ref_path) as f:
    return dict(np.load(f))


def fid_from_images(images, ref_path, batch_size = 64, device = torch.device('cuda'), detector = None):
  """
  FID of a tensor of samples, without writing PNGs. Quantised exactly as EDM's generate.py does before saving.
  :param images : float tensor of shape (N, C, H, W) in [-1, 1]
  :param ref_path : .npz path or URL of the reference statistics
  :return : FID as a float
  """
  if detector is None:
    detector = load_detector(device)
  images = (images * 127.5 + 128).clip(0, 255).to(torch.uint8)
  batches = images.split(batch_size)
  mu, sigma = inception_stats_from_batches(detector, batches, device, num_images = images.shape[0])
  ref = load_ref_stats(ref_path)
  return calculate_fid_from_inception_stats(mu, sigma, ref['mu'], ref['sigma'])


'''
=====================================
Command line
=====================================
'''


def calc(args):
  # FID of a folder of images
  print(f'Loading dataset reference statistics from "{args.ref}" ...')
  ref = load_ref_stats(args.ref)
  detector = load_detector(args.device, use_pkl = args.use_pkl)
  mu, sigma = calculate_inception_stats(
    image_path = args.images,
    num_expected = args.num,
    seed = args.seed,
    max_batch_size = args.batch,
    num_workers = args.num_workers,
    device = args.device,
    detector = detector,
  )
  print('Calculating FID ...')
  fid = calculate_fid_from_inception_stats(mu, sigma, ref['mu'], ref['sigma'])
  print(f'{fid:g}')


def ref(args):
  # Reference statistics of a dataset
  detector = load_detector(args.device, use_pkl = args.use_pkl)
  mu, sigma = calculate_inception_stats(
    image_path = args.data,
    max_batch_size = args.batch,
    num_workers = args.num_workers,
    device = args.device,
    detector = detector,
  )
  print(f'Saving dataset reference statistics to "{args.dest}" ...')
  if os.path.dirname(args.dest):
    os.makedirs(os.path.dirname(args.dest), exist_ok = True)
  np.savez(args.dest, mu = mu, sigma = sigma)
  print('Done.')


def get_parser():
  """
  :return : the argparse.ArgumentParser with the calc and ref commands
  """
  parser = argparse.ArgumentParser(description = "Calculate Frechet Inception Distance (FID) as in EDM.")
  subparsers = parser.add_subparsers(dest = "command", required = True)

  common = argparse.ArgumentParser(add_help = False)
  common.add_argument("--batch", default = 64, type = int, required = False, help = "maximum batch size")
  common.add_argument("--num_workers", default = 3, type = int, required = False)
  common.add_argument("--device", default = "cuda", type = str, required = False)
  common.add_argument("--use_pkl", action = "store_true", help = "use EDM's Inception .pkl (needs the EDM repo on the PYTHONPATH)")

  calc_parser = subparsers.add_parser("calc", parents = [common], help = "calculate FID for a given set of images")
  calc_parser.add_argument("--images", type = str, required = True, help = "folder or zip of images")
  calc_parser.add_argument("--ref", type = str, required = True, help = "dataset reference statistics, .npz path or URL")
  calc_parser.add_argument("--num", default = 50000, type = int, required = False, help = "number of images to use")
  calc_parser.add_argument("--seed", default = 0, type = int, required = False, help = "random seed for selecting the images")
  calc_parser.set_defaults(func = calc)

  ref_parser = subparsers.add_parser("ref", parents = [common], help = "calculate dataset reference statistics needed by calc")
  ref_parser.add_argument("--data", type = str, required = True, help = "folder or zip of the dataset")
  ref_parser.add_argument("--dest", type = str, required = True, help = "destination .npz file")
  ref_parser.set_defaults(func = ref)
  return parser


if __name__ == "__main__":
  args = get_parser().parse_args()
  args.func(args)
