import os
import math
import time
import copy
from abc import ABC, abstractmethod
import cv2
import numpy as np
import tqdm
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
from einops import reduce  
from Unet import Unet
from EMA import EMAHelper
sns.set_style("darkgrid")

def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
  if schedule_name == "linear":
    scale = 1000 / num_diffusion_timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype = np.float64)
  elif schedule_name == "cosine":
    return betas_for_alpha_bar(num_diffusion_timesteps, lambda t : math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2)
  elif schedule_name == "sqrt":
    return betas_for_alpha_bar(num_diffusion_timesteps, lambda t : 1. - math.sqrt(t + 0.0001))
  elif schedule_name == "sigmoid":
    start, end, tau = -3.0, 3.0, 0.7
    v_start = torch.tensor(start / tau).sigmoid()
    v_end = torch.tensor(end / tau).sigmoid()
    return betas_for_alpha_bar(num_diffusion_timesteps, lambda t : float((v_end - torch.tensor((t * (end - start) + start) / tau).sigmoid()) / (v_end - v_start)))
  raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta = 0.999):
  """
  Discretise a continuous alpha_bar(t), t in [0, 1] : beta_i = 1 - alpha_bar(t_{i+1}) / alpha_bar(t_i).
  """
  betas = []
  for i in range(num_diffusion_timesteps):
    t1 = i / num_diffusion_timesteps
    t2 = (i + 1) / num_diffusion_timesteps
    betas.append(1 - alpha_bar(t2) / alpha_bar(t1))
  return np.array(betas, dtype = np.float64).clip(0, max_beta)


def extract_into_tensor(arr, timesteps, broadcast_shape):
  """
  Extract values from a 1-D numpy array for a batch of indices.
  :param arr : the 1-D numpy array
  :param timesteps : a tensor of indices into array to extract
  :param broadcast_shape : a large shape of K dimensions with the batch dimension equal to the length of timesteps
  :return : a tensor of shape [batch_size, 1, ...] where the shape has K dims
  """
  result = torch.from_numpy(arr).to(device = timesteps.device)[timesteps].float()
  while len(result.shape) < len(broadcast_shape):
    result = result[..., None]
  return result.expand(broadcast_shape)


class GaussianDiffusion(object):
  def __init__(
    self,
    noise_schedule,
    num_diffusion_steps,
    num_sampling_steps,
    rescale_timesteps = False,
    cfg_scale = 1.0,
    obj = "eps",
    clipped_denoiser = True,
  ):
    """
    :param obj : what the network predicts, "eps" (the noise) or "score_fn" (sigma_t^2 * score = -sigma_t * eps) or "x_data" (the data itself)
    :param cfg_scale : classifier-free guidance weight, 1.0 = no guidance (only used when a condition is passed)
    :param clipped_denoiser : clip the predicted x_0 to [-1, 1] while sampling (for data normalised to [-1, 1])
    """
    assert obj in ("eps", "score_fn", "x_data"), f"unknown objective: {obj}"
    self.rescale_timesteps = rescale_timesteps
    self.cfg_scale = cfg_scale
    self.clipped_denoiser = clipped_denoiser
    self.obj = obj
    self.betas = np.array(get_named_beta_schedule(noise_schedule, num_diffusion_steps), dtype = np.float64)
    assert len(self.betas.shape) == 1, "betas must be 1-D"
    assert (self.betas > 0).all() and (self.betas <= 1).all(), "betas must be in (0, 1]"

    self.num_timesteps = int(self.betas.shape[0])
    self.num_sampling_steps = num_sampling_steps
    self.sampling_indices = np.arange(0, self.num_timesteps, self.num_timesteps // self.num_sampling_steps)

    self.alphas = 1.0 - self.betas
    self.alphas_cumprod = np.cumprod(self.alphas, axis = 0)
    self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
    self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
    assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

    # q(x_t | x_0) = N(x_t | x_0 * sqrt(alpha_bar_t), (1 - alpha_bar_t) * I)
    self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
    self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
    self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)

    # For reconstructing x_0 from x_t and eps
    self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
    self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1.0)

    # Posterior q(x_{t-1} | x_t, x_0)
    self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
    # Clamp first step (variance is 0 at t = 0)
    self.posterior_log_variance_clipped = np.log(np.append(self.posterior_variance[1], self.posterior_variance[1:]))
    self.posterior_mean_coef1 = self.betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod) # x_0
    self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * np.sqrt(self.alphas) / (1.0 - self.alphas_cumprod) # x_t

  def q_mean_variance(self, x_start, timesteps):
    """
    Get the distribution q(x_t | x_0) = N(x_t | x_0 * sqrt(alpha_bar_t), (1 - alpha_bar_t) * I).
    :param x_start : [N x C x ...] tensor of completely denoised inputs
    :param timesteps : 1-D tensor of diffusion timestep indices
    :return : (mean, variance) each of x_start.shape
    """
    mean = extract_into_tensor(self.sqrt_alphas_cumprod, timesteps, x_start.shape) * x_start
    var = extract_into_tensor(1.0 - self.alphas_cumprod, timesteps, x_start.shape)
    return mean, var

  def q_sample(self, x_start, timesteps, gaussian_noise):
    """
    Sample from q(x_t | x_0) using the reparameterization trick :
      x_t = x_0 * sqrt(alpha_bar_t) + sqrt(1 - alpha_bar_t) * eps
    :param x_start : completely denoised input
    :param timesteps : 1-D tensor of diffusion timestep indices
    :param gaussian_noise : pre-sampled noise of the same shape as x_start
    :return : noisy x_t
    """
    assert gaussian_noise.shape == x_start.shape
    weighted_x0 = extract_into_tensor(self.sqrt_alphas_cumprod, timesteps, x_start.shape) * x_start
    weighted_noise = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape) * gaussian_noise
    return weighted_x0 + weighted_noise

  def q_posterior_mean_variance(self, x_start, x_t, timesteps):
    """
    Mean and variance of the diffusion posterior q(x_{t-1} | x_t, x_0).
    :param x_start : completely denoised input x_0
    :param x_t : noisy input at timestep t
    :param timesteps : 1-D tensor of diffusion timestep indices
    :return : (posterior_mean, posterior_variance)
    """
    assert x_start.shape == x_t.shape
    posterior_mean = extract_into_tensor(self.posterior_mean_coef1, timesteps, x_start.shape) * x_start \
      + extract_into_tensor(self.posterior_mean_coef2, timesteps, x_start.shape) * x_t
    posterior_variance = extract_into_tensor(self.posterior_variance, timesteps, x_start.shape)
    return posterior_mean, posterior_variance

  def sliced_score_matching(self, x_start, timesteps, gaussian_noise):
    """
    Compute the sliced score matching loss (the objective used in score-based models).
    :param x_start : completely denoised input x_0
    :param timesteps : 1-D tensor of diffusion timestep indices
    :param gaussian_noise : pre-sampled noise of the same shape as x_start
    :return : loss
    """
    assert gaussian_noise.shape == x_start.shape
    x_t = self.q_sample(x_start, timesteps, gaussian_noise)
    score = -gaussian_noise / extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape)
    return score

  def score_matching(self, x_start, timesteps, gaussian_noise): 
    pass 

  def x_data_regression(self, x_start, timesteps, gaussian_noise): 
    pass 

  def eps_regression(self, x_start, timesteps, gaussian_noise): 
    pass 

  def ddim_sampling(self, model, shape, condition = None, eta = 0.0, device = "cuda"):
    """
    Sample from the model using DDIM (deterministic) or DDPM (stochastic) sampling.
    :param model : the denoising model
    :param shape : the shape of the samples to generate
    :param condition : optional condition for conditional generation
    :param eta : 0.0 = deterministic DDIM sampling, 1.0 = stochastic DDPM sampling
    :return : generated samples
    """
    pass
  
  def vector_field(self, model, shape, condition = None, device = "cuda"):
    """
    Compute the vector field of the probability flow ODE.
    :param model : the denoising model
    :param shape : the shape of the samples to generate
    :param condition : optional condition for conditional generation
    :return : vector field function f(x, t)
    """
    pass

  def ddpm_sampling(self, model, shape, condition = None, device = "cuda", order = 2):
    """
    Sample from the model using DDPM (stochastic) sampling.
    :param model : the denoising model
    :param shape : the shape of the samples to generate
    :param condition : optional condition for conditional generation
    :return : generated samples
    """
    pass
  
  def probability_flow_ode_sampling(self, model, shape, condition = None, device = "cuda"): 
    pass 
  

  def fast_ode_solver_sampling(self, model, shape, condition = None, device = "cuda"):
    """
    Sample from the model using a fast ODE solver (e.g. DPM-Solver).
    :param model : the denoising model
    :param shape : the shape of the samples to generate
    :param condition : optional condition for conditional generation
    :return : generated samples
    """
    pass
  
     