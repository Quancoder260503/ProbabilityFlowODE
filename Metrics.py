import os
import glob
import numpy as np
import torch
import tqdm
from PIL import Image
from scipy import linalg
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3


class InceptionFeatureExtractor(object):
  def __init__(self, device = "cuda", batch_size = 64):
    self.device = device
    self.batch_size = batch_size
    self.model = FeatureExtractorInceptionV3("inception-v3-compat", ["2048", "logits_unbiased"]).to(device).eval()

  @staticmethod
  def to_uint8_rgb(images):
    """
    :param images : float tensor in [-1, 1] or uint8 tensor in [0, 255], shape (B, 1 or 3, H, W)
    :return : uint8 tensor of shape (B, 3, H, W), the extractor resizes to 299 x 299 itself
    """
    if images.dtype != torch.uint8:
      images = (((images + 1.0) / 2.0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    if images.shape[1] == 1:  
      images = images.repeat(1, 3, 1, 1)
    return images
  

  @torch.no_grad()
  def extract(self, images):
    pool, logits = self.model(self.to_uint8_rgb(images).to(self.device))
    return {
      "pool" : pool.cpu().numpy().astype(np.float64), 
      "logits" : logits.cpu().numpy().astype(np.float64)
    }

  def extract_from_loader(self, loader, max_samples = 50000):
    features = {
      "pool" : [], 
      "logits" : []
    }
    num_seen = 0
    for images, _ in tqdm.tqdm(loader, desc = "Extracting real features"):
      images = images[: max_samples - num_seen]
      batch_features = self.extract(images)
      for key in features:
        features[key].append(batch_features[key])
      num_seen += images.shape[0]
      if num_seen >= max_samples:
        break
    return {key : np.concatenate(value, axis = 0) for key, value in features.items()}

  def extract_from_folder(self, samples_folder, extension = "png"):
    """
    :param samples_folder : folder of generated images, e.g. the image_folder written by Runner.sample_fid
    :return : dict of stacked features
    """
    paths = sorted(glob.glob(os.path.join(samples_folder, f"*.{extension}")))
    assert len(paths) > 0, f"no .{extension} images found in {samples_folder}"
    features = {"pool" : [], "logits" : []}
    for start in tqdm.tqdm(range(0, len(paths), self.batch_size), desc = "Extracting generated features"):
      batch = [np.array(Image.open(p).convert("RGB")) for p in paths[start : start + self.batch_size]]  
      images = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2) 
      batch_features = self.extract(images)
      for key in features:
        features[key].append(batch_features[key])
    return {key : np.concatenate(value, axis = 0) for key, value in features.items()}


def save_features(path, features):
  np.savez(path, **features)


def load_features(path):
  data = np.load(path)
  return {key : data[key] for key in data.files}


def frechet_inception_distance(real_features, fake_features, eps = 1e-6):
  """
  FID = ||mu_r - mu_f||^2 + Tr(Sigma_r + Sigma_f - 2 (Sigma_r Sigma_f)^(1/2))
  :param real_features, fake_features : arrays of shape (N, D)
  """
  mu_r, sigma_r = real_features.mean(axis = 0), np.cov(real_features, rowvar = False)
  mu_f, sigma_f = fake_features.mean(axis = 0), np.cov(fake_features, rowvar = False)

  covmean = linalg.sqrtm(sigma_r.dot(sigma_f)) # (newer scipy versions removed the old disp argument)
  if not np.isfinite(covmean).all(): # singular product, add a small diagonal offset
    offset = np.eye(sigma_r.shape[0]) * eps
    covmean = linalg.sqrtm((sigma_r + offset).dot(sigma_f + offset))
  covmean = covmean.real # tiny imaginary parts come from numerical error

  diff = mu_r - mu_f
  return float(diff.dot(diff) + np.trace(sigma_r) + np.trace(sigma_f) - 2.0 * np.trace(covmean))


def kernel_inception_distance(real_features, fake_features, num_subsets = 100, subset_size = 1000, seed = 0):
  """
  Unbiased MMD^2 with the polynomial kernel k(x, y) = (x^T y / D + 1)^3, averaged over random subsets.
  :return : (mean, std) over the subsets
  """
  rng = np.random.default_rng(seed)
  dim = real_features.shape[1]
  m = min(subset_size, len(real_features), len(fake_features))
  values = []
  for _ in range(num_subsets):
    x = real_features[rng.choice(len(real_features), m, replace = False)]
    y = fake_features[rng.choice(len(fake_features), m, replace = False)]
    k_xx = (x @ x.T / dim + 1.0) ** 3
    k_yy = (y @ y.T / dim + 1.0) ** 3
    k_xy = (x @ y.T / dim + 1.0) ** 3
    mmd = (k_xx.sum() - np.trace(k_xx)) / (m * (m - 1)) + (k_yy.sum() - np.trace(k_yy)) / (m * (m - 1)) - 2.0 * k_xy.mean()
    values.append(mmd)
  return float(np.mean(values)), float(np.std(values))


def inception_score(fake_logits, splits = 10):
  """
  IS = exp( E_x [ KL( p(y | x) || p(y) ) ] ), computed on `splits` chunks.
  :return : (mean, std) over the chunks
  """
  logits = fake_logits - fake_logits.max(axis = 1, keepdims = True)
  probs = np.exp(logits) / np.exp(logits).sum(axis = 1, keepdims = True) # p(y | x)
  scores = []
  for chunk in np.array_split(probs, splits):
    p_y = chunk.mean(axis = 0, keepdims = True) # p(y)
    kl = (chunk * (np.log(chunk + 1e-12) - np.log(p_y + 1e-12))).sum(axis = 1)
    scores.append(np.exp(kl.mean()))
  return float(np.mean(scores)), float(np.std(scores))


def pairwise_distances(x, y, device = "cpu", chunk_size = 4096):
  """
  Euclidean distances between the rows of x (N, D) and y (M, D), in chunks to bound memory.
  :return : array of shape (N, M)
  """
  y_t = torch.from_numpy(y).float().to(device)
  rows = []
  for start in range(0, len(x), chunk_size):
    x_t = torch.from_numpy(x[start : start + chunk_size]).float().to(device)
    rows.append(torch.cdist(x_t, y_t).cpu().numpy())
  return np.concatenate(rows, axis = 0)


def knn_radii(features, k, device = "cpu"):
  """
  Distance from each point to its k-th nearest neighbour in the same set (the point itself excluded).
  """
  distances = pairwise_distances(features, features, device)
  return np.sort(distances, axis = 1)[:, k] # column 0 is the point itself


def precision_recall(real_features, fake_features, k = 3, device = "cpu"):
  """
  Precision : fraction of generated samples inside the real manifold (union of k-NN balls of the real samples).
  Recall : fraction of real samples inside the generated manifold.
  """
  real_radii = knn_radii(real_features, k, device)
  fake_radii = knn_radii(fake_features, k, device)
  distances = pairwise_distances(real_features, fake_features, device) # (N_real, N_fake)
  precision = (distances <= real_radii[:, None]).any(axis = 0).mean()
  recall = (distances <= fake_radii[None, :]).any(axis = 1).mean()
  return float(precision), float(recall)


def density_coverage(real_features, fake_features, k = 5, device = "cpu"):
  """
  Density : average number of real k-NN balls containing each generated sample, divided by k (can exceed 1).
  Coverage : fraction of real samples whose k-NN ball contains at least one generated sample.
  """
  real_radii = knn_radii(real_features, k, device)
  distances = pairwise_distances(real_features, fake_features, device)
  inside = distances <= real_radii[:, None] # (N_real, N_fake)
  density = inside.sum(axis = 0).mean() / k
  coverage = inside.any(axis = 1).mean()
  return float(density), float(coverage)


class GenerativeModelEvaluator(object):
  """
  Usage :
    evaluator = GenerativeModelEvaluator(device = "cuda")
    real = evaluator.real_features(train_loader, cache_path = "fid_stats/cifar10_train.npz")
    fake = evaluator.extractor.extract_from_folder("gen_image")
    results = evaluator.evaluate(real, fake)
  """
  ALL_METRICS = (
    "fid", 
    "kid", 
    "is", 
    "precision_recall", 
    "density_coverage"
  )

  def __init__(self, device = "cuda", batch_size = 64, max_knn_samples = 10000):
    """
    :param max_knn_samples : sample size for the k-NN metrics, which need N x N distance matrices
    """
    self.device = device
    self.max_knn_samples = max_knn_samples
    self.extractor = InceptionFeatureExtractor(device = device, batch_size = batch_size)

  def real_features(self, loader, max_samples = 50000, cache_path = None):
    """
    Real-data features are the same for every model, so they are cached to cache_path after the first run.
    """
    if cache_path is not None and os.path.exists(cache_path):
      return load_features(cache_path)
    features = self.extractor.extract_from_loader(loader, max_samples)
    if cache_path is not None:
      os.makedirs(os.path.dirname(cache_path) or ".", exist_ok = True)
      save_features(cache_path, features)
    return features

  def subsample(self, features, seed = 0):
    if len(features) <= self.max_knn_samples:
      return features
    index = np.random.default_rng(seed).choice(len(features), self.max_knn_samples, replace = False)
    return features[index]

  def evaluate(self, real, fake, metrics = ALL_METRICS):
    """
    :param real, fake : feature dicts from the extractor
    :return : dict of metric name -> value
    """
    results = {}
    if "fid" in metrics:
      results["fid"] = frechet_inception_distance(real["pool"], fake["pool"])
    if "kid" in metrics:
      results["kid_mean"], results["kid_std"] = kernel_inception_distance(real["pool"], fake["pool"])
    if "is" in metrics:
      results["is_mean"], results["is_std"] = inception_score(fake["logits"])
    if "precision_recall" in metrics or "density_coverage" in metrics:
      real_pool, fake_pool = self.subsample(real["pool"]), self.subsample(fake["pool"], seed = 1)
      if "precision_recall" in metrics:
        results["precision"], results["recall"] = precision_recall(real_pool, fake_pool, device = self.device)
      if "density_coverage" in metrics:
        results["density"], results["coverage"] = density_coverage(real_pool, fake_pool, device = self.device)
    return results