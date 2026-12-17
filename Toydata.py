"""
Small 2D datasets for toy experiments, mostly to show how sampling based algorithms
(diffusion, flow matching, ...) move noise onto a target shape.
"""
import numpy as np
import torch
from matplotlib.textpath import TextPath
from matplotlib.path import Path
from matplotlib.font_manager import FontProperties
from sklearn.datasets import make_swiss_roll, make_moons, make_gaussian_quantiles, make_circles, make_blobs


'''
===============================================
  Hand-made shapes
===============================================
'''

def get_text_samples(num_samples : int = 400, text : str = "Hi", font_weight : str = "bold", text_height : float = 2.0) -> np.ndarray:
  """
  Points spread uniformly inside the letters of a piece of text.

  :param num_samples : number of points
  :param text : the text to draw
  :param font_weight : e.g. "bold" or "normal"
  :param text_height : height of the text after scaling
  :return : (num_samples, 2) array, centred at the origin
  """
  text_path = TextPath((0, 0), text, size = 1.0, prop = FontProperties(family = "DejaVu Sans", weight = font_weight))
  (x_min, y_min), (x_max, y_max) = text_path.get_extents().get_points()
  outlines = [Path(polygon) for polygon in text_path.to_polygons()]

  ## rejection sampling : draw points in the bounding box, keep the ones inside the letters.
  ## a point inside an odd number of outlines is inside a letter (this handles the holes in "o", "e", ...)
  samples = []
  while len(samples) < num_samples:
    candidates = np.random.uniform([x_min, y_min], [x_max, y_max], (4 * num_samples, 2))
    inside = sum(outline.contains_points(candidates).astype(int) for outline in outlines) % 2 == 1
    samples.extend(candidates[inside])
  samples = np.array(samples[: num_samples])

  samples = samples - samples.mean(axis = 0)
  return samples / (y_max - y_min) * text_height


'''
Adapted from :
https://github.com/helblazer811/Diffusion-Explorer/blob/0dcfab92b2898f77553257c3642eb8c3aaf31f9a/diffusion-explorer/apps/continuity-equation-explainer/scripts/generate_smiley_face.py#L15
'''
def make_smiley_face(num_samples : int = 400) -> np.ndarray:
  """
  Smiley face made of small Gaussians : two eyes, a nose and a mouth made of 12 Gaussians along an arc.

  :param num_samples : number of points
  :return : (num_samples, 2) array, centred and scaled to std 1.4
  """
  std = 0.04
  left_eye = np.array([-0.35, -0.6])
  right_eye = np.array([0.35, -0.6])
  nose = np.array([0.0, -0.15])

  ## the mouth gets 3x the points of an eye, the nose half
  n_eye = int(num_samples * 1.0 / 5.5)
  n_nose = int(num_samples * 0.5 / 5.5)
  n_mouth = num_samples - 2 * n_eye - n_nose

  ## mouth centres along an arc of radius 0.6, from 0.2 pi to 0.8 pi
  radius = 0.6
  angles = np.linspace(0.2 * np.pi, 0.8 * np.pi, 12)
  mouth_centers = np.stack([radius * np.cos(angles), 0.5 + radius * np.sin(angles) - radius], axis = 1)
  mouth_idx = np.arange(n_mouth) % len(mouth_centers)   # share the points evenly between the 12 Gaussians

  samples = np.concatenate([
    np.random.normal(left_eye, std, (n_eye, 2)),
    np.random.normal(right_eye, std, (n_eye, 2)),
    np.random.normal(nose, std, (n_nose, 2)),
    mouth_centers[mouth_idx] + std * np.random.randn(n_mouth, 2),
  ])

  samples = samples - samples.mean(axis = 0)
  samples = samples / samples.std() * 1.4
  ## the positions above use screen coordinates (y pointing down), so flip to make the face upright
  return -samples


def get_mixture_of_gaussian(num_samples : int = 400, means = ((3.0, 2.0), (3.0, -2.0)), std : float = 0.04) -> np.ndarray:
  """
  Equal mixture of isotropic Gaussians.

  :param num_samples : number of points
  :param means : centre of each component
  :param std : standard deviation of every component
  :return : (num_samples, 2) array
  """
  means = np.asarray(means, dtype = float)
  component = np.arange(num_samples) % len(means)
  return means[component] + std * np.random.randn(num_samples, 2)


'''
===============================================
  sklearn datasets
===============================================
'''

sklearn_dataset_config = {
  'blobs' : (make_blobs, dict(n_features = 2, centers = 3, cluster_std = 0.5)),
  'moons' : (make_moons, dict(noise = 0.05)),
  'circles' : (make_circles, dict(noise = 0.05, factor = 0.5)),
  'swiss_roll' : (make_swiss_roll, dict(noise = 0.1)),
  'gaussian_quantiles' : (make_gaussian_quantiles, dict(n_features = 2, n_classes = 3)),
}


def get_dataset_samples(dataset = 'blobs', n_samples = 2000, random_state = 42, **kwargs):
  """
  :param dataset : one of the keys of sk_learn_dataset_config 
  :param n_samples : number of points
  :param random_state : seed passed to sklearn
  :param kwargs : overrides for the sklearn generator, e.g. noise = 0.1
  :return : (X, y), float tensor (n_samples, 2) and long tensor (n_samples,) of labels
  """
  if dataset not in sklearn_dataset_config:
    raise ValueError(f"Unknown dataset '{dataset}', choose from : {list(sklearn_dataset_config)}")

  make_fn, defaults = sklearn_dataset_config[dataset]
  X, y = make_fn(n_samples = n_samples, random_state = random_state, **{**defaults, **kwargs})

  ## the swiss roll is 3D, its (x, z) plane is the 2D spiral
  if dataset == 'swiss_roll':
    X = X[:, [0, 2]]

  return torch.tensor(X, dtype = torch.float32), torch.tensor(y, dtype = torch.long)
