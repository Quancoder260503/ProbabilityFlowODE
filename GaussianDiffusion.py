import os
import math
import time
import copy
from abc import ABC, abstractmethod
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
from einops import reduce
import torch.autograd as autograd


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
  :param timesteps : a tensor of indices into array to extract. Long -> exact lookup,
                     float -> linear interpolation between the two neighbouring entries (continuous time)
  :param broadcast_shape : a large shape of K dimensions with the batch dimension equal to the length of timesteps
  :return : a tensor of shape [batch_size, 1, ...] where the shape has K dims
  """
  table = torch.from_numpy(arr).to(device = timesteps.device)
  if timesteps.is_floating_point():
    t = timesteps.double().clamp(0, len(arr) - 1)
    lo = t.floor().long()
    hi = (lo + 1).clamp(max = len(arr) - 1)
    w = t - lo.double()
    result = ((1 - w) * table[lo] + w * table[hi]).float()
  else:
    result = table[timesteps].float()
  while len(result.shape) < len(broadcast_shape):
    result = result[..., None]
  return result.expand(broadcast_shape)



class GaussianDiffusion(object):
  def __init__(
    self,
    noise_schedule,
    num_diffusion_steps,
    rescale_timesteps = False,
    cfg_scale = 1.0,
    obj = "score_fn",
    clipped_denoiser = True,
    lower_clip = -1.,
    upper_clip = 1.,
    clipping = True,
    num_slice_proj_vectors = 1,
    continuous_time_model = True,
  ):
    """
    :param obj : what the network predicts, "eps" (the noise) or "score_fn" (sigma_t^2 * score = -sigma_t * eps) or "x_data" (the data itself)
    :param rescale_timesteps : feed t * 1000 / num_timesteps to the model instead of t (so the time embedding always sees [0, 1000))
    :param cfg_scale : classifier-free guidance weight, 1.0 = no guidance (only used when a condition is passed)
    :param clipped_denoiser : clip the predicted x_0 to [lower_clip, upper_clip] while sampling (for data normalised to [-1, 1])
    :param clipping : alias kept for backward compatibility, x_0 is clipped if clipped_denoiser or clipping is True
    :param num_slice_proj_vectors : number of random projections v per sample in sliced score matching
    :param continuous_time_model : the model accepts float t (e.g. a sinusoidal / Fourier embedding). If False, t is rounded
                                   to the nearest integer before the model call, so RK stages at fractional t only get
                                   an approximate network evaluation (the schedule itself is still continuous)
    """
    assert obj in ("eps", "score_fn", "x_data"), f"unknown objective: {obj}"
    self.rescale_timesteps = rescale_timesteps
    self.cfg_scale = cfg_scale
    self.clipped_denoiser = clipped_denoiser
    self.obj = obj
    self.num_slice_proj_vectors = num_slice_proj_vectors
    self.continuous_time_model = continuous_time_model
    self.betas = np.array(get_named_beta_schedule(noise_schedule, num_diffusion_steps), dtype = np.float64)
    assert len(self.betas.shape) == 1, "betas must be 1-D"
    assert (self.betas > 0).all() and (self.betas <= 1).all(), "betas must be in (0, 1]"
    print(f"Training using {obj}")
    self.num_timesteps = int(self.betas.shape[0])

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

    # Continuous-time view of the schedule, with time s measured in index units, s in [0, N - 1].
    # log alpha_bar(s) is the linear interpolation of log alpha_bar_i, so on [i, i + 1]
    #   beta(s) = -d log alpha_bar(s) / ds = -log(alpha_{i + 1})  (~ beta_{i + 1}, the per-step beta)
    # We store beta at the midpoints s = i + 0.5 and interpolate, so beta(s) is smooth for RK solvers.
    self.log_alphas_cumprod = np.log(self.alphas_cumprod)
    self.continuous_betas = np.append(-np.log(self.alphas[1:]), -np.log(self.alphas[-1])) # beta(i + 0.5)

    self.clipping = clipping
    self.lower_clip = lower_clip
    self.upper_clip = upper_clip

  '''
  ===============================================
    Continuous-time schedule helpers
  ===============================================
  '''

  def alpha_sigma(self, timesteps, broadcast_shape):
    """
    sqrt(alpha_bar(t)) and sqrt(1 - alpha_bar(t)) for integer (exact) or float (interpolated in log space) t.
    """
    if timesteps.is_floating_point():
      log_ab = extract_into_tensor(self.log_alphas_cumprod, timesteps, broadcast_shape)
      alpha_bar = log_ab.exp()
      return alpha_bar.sqrt(), (1.0 - alpha_bar).clamp(min = 1e-12).sqrt()
    return extract_into_tensor(self.sqrt_alphas_cumprod, timesteps, broadcast_shape), \
      extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, timesteps, broadcast_shape)

  def continuous_beta(self, timesteps, broadcast_shape):
    """
    beta(s) = -d log alpha_bar(s) / ds, in index units, so that dx/ds = -0.5 * beta(s) * (x + score).
    """
    return extract_into_tensor(self.continuous_betas, timesteps.double() - 0.5, broadcast_shape)

  def model_output(self, model, x, t, condition = None):
    """
    Call the network, handling rounding for discrete-time models, timestep rescaling and classifier-free guidance.
    The model is called as model(x, t) without a condition, or model(x, t, condition) with one.
    For CFG, model(x, t, None) is used as the unconditional branch.
    """
    if t.is_floating_point() and not self.continuous_time_model:
      t = t.round().long()
    if self.rescale_timesteps:
      t = t.float() * (1000.0 / self.num_timesteps)
    if condition is None:
      return model(x, t)
    out_cond = model(x, t, condition)
    if self.cfg_scale == 1.0:
      return out_cond
    out_uncond = model(x, t, None)
    return out_uncond + self.cfg_scale * (out_cond - out_uncond)

  def predict_eps_x0(self, model_out, x, alpha_t, sigma_t, clip = None, lower_clip = None, upper_clip = None):
    """
    Turn the raw network output into (eps, x_0) for whichever parameterisation obj is.
      eps      : eps
      score_fn : model outputs sigma_t^2 * score = -sigma_t * eps  =>  eps = -out / sigma_t
      x_data   : x_0
    If clip is on, x_0 is clipped and eps is recomputed from the clipped x_0 so the two stay consistent.
    """
    if self.obj == "eps":
      eps = model_out
      x0 = (x - sigma_t * eps) / alpha_t
    elif self.obj == "score_fn":
      eps = -model_out / sigma_t
      x0 = (x - sigma_t * eps) / alpha_t
    elif self.obj == "x_data":
      x0 = model_out
      eps = (x - alpha_t * x0) / sigma_t
    else:
      raise ValueError(f"Unknown objective: {self.obj}")

    clip = (self.clipped_denoiser or self.clipping) if clip is None else clip
    if clip:
      lower_clip = self.lower_clip if lower_clip is None else lower_clip
      upper_clip = self.upper_clip if upper_clip is None else upper_clip
      x0 = x0.clamp(lower_clip, upper_clip)
      eps = (x - alpha_t * x0) / sigma_t
    return eps, x0

  '''
  ===============================================
    Forward process
  ===============================================
  '''

  def q_mean_variance(self, x_start, timesteps):
    """
    Get the distribution q(x_t | x_0) = N(x_t | x_0 * sqrt(alpha_bar_t), (1 - alpha_bar_t) * I).
    :param x_start : [N x C x ...] tensor of completely denoised inputs
    :param timesteps : 1-D tensor of diffusion timestep indices
    :return : (mean, variance) each of x_start.shape
    """
    alpha_t, sigma_t = self.alpha_sigma(timesteps, x_start.shape)
    return alpha_t * x_start, sigma_t ** 2

  def q_sample(self, x_start, timesteps, gaussian_noise):
    """
    Sample from q(x_t | x_0) using the reparameterization trick :
      x_t = x_0 * sqrt(alpha_bar_t) + sqrt(1 - alpha_bar_t) * eps
    :param x_start : completely denoised input
    :param timesteps : 1-D tensor of diffusion timestep indices (long), or float t for continuous-time training
    :param gaussian_noise : pre-sampled noise of the same shape as x_start
    :return : noisy x_t
    """
    assert gaussian_noise.shape == x_start.shape
    alpha_t, sigma_t = self.alpha_sigma(timesteps, x_start.shape)
    return alpha_t * x_start + sigma_t * gaussian_noise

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

  '''
  ===============================================
    Training objectives
  ===============================================
  '''

  def sliced_score_matching(self, model, x_start, timesteps, gaussian_noise, variance_reduction = False):
    """
    Compute the sliced score matching loss (Song et al 2019), applied to the noisy marginal p_t(x_t).
    :param x_start : completely denoised input x_0
    :param timesteps : 1-D tensor of diffusion timestep indices
    :param gaussian_noise : pre-sampled noise of the same shape as x_start
    :param variance_reduction : use 0.5 * ||s||^2 instead of 0.5 * (v^T s)^2 (SSM-VR, valid for Gaussian v)
    :return : loss

    For a score network s(x), with v ~ N(0, I) :
      E_v (v^T s(x) - v^T grad log p(x))^2 = 2 * [ v^T grad_x(s(x)) v + 0.5 * (v^T s(x))^2 ] + const
    so no access to the true score is needed. Same parameterisation as the tweedie loss : the network
    outputs out = sigma_t^2 * s. Weighting the loss by lambda(t) = sigma_t^4 (as the tweedie loss implicitly does) gives
      sigma_t^4 * [ v^T grad(out / sigma_t^2) v + 0.5 * (v^T out / sigma_t^2)^2 ] = sigma_t^2 * v^T grad(out) v + 0.5 * (v^T out)^2
    which keeps every term O(1) for all t.
    """
    assert gaussian_noise.shape == x_start.shape
    reduce_dims = tuple(range(1, len(x_start.shape)))
    with torch.enable_grad():
      x_t = self.q_sample(x_start, timesteps, gaussian_noise).detach().requires_grad_(True)
      _, sigma_t = self.alpha_sigma(timesteps, x_start.shape)
      sigma2 = sigma_t[(slice(None),) + (0,) * (len(x_start.shape) - 1)] ** 2 # (B, )
      out = model(x_t, timesteps) # (B, D), = sigma_t^2 * score
      total_obj = 0.
      for _ in range(self.num_slice_proj_vectors):
        v = torch.randn_like(x_t) # (B, D)
        out_v = (out * v).sum(dim = reduce_dims) # (B, )
        grad_out_v = autograd.grad(out_v.sum(), x_t, create_graph = True)[0] # (B, D) = (grad out)^T v
        v_grad_v = (v * grad_out_v).sum(dim = reduce_dims) # (B, ) = v^T (grad out) v
        if variance_reduction:
          sq = 0.5 * (out ** 2).sum(dim = reduce_dims)
        else:
          sq = 0.5 * out_v ** 2
        total_obj = total_obj + (sigma2 * v_grad_v + sq).mean()
    return total_obj / self.num_slice_proj_vectors

  def tweedie_score_matching(self, model, x_start, timesteps, gaussian_noise):
    # Although the tweedie formula is -eps / sigma ^ 2, we can ignore the sigma ^ 2 term since it is a constant
    # and to avoid numerical instability during training
    # => the network learns sigma_t^2 * score(x_t) = -sigma_t * eps
    assert gaussian_noise.shape == x_start.shape
    x_t = self.q_sample(x_start, timesteps, gaussian_noise)
    alpha_t, _ = self.alpha_sigma(timesteps, x_start.shape)
    estimated_score = (x_t - alpha_t * x_start)
    pred_score = model(x_t, timesteps)
    return F.mse_loss(pred_score, -estimated_score, reduction = "mean")

  def score_matching_regression(self, model, x_start, timesteps, gaussian_noise, type = "tweedie"):
    if type == "tweedie":
      return self.tweedie_score_matching(model, x_start, timesteps, gaussian_noise)
    elif type == "sliced":
      return self.sliced_score_matching(model, x_start, timesteps, gaussian_noise)
    else:
      raise ValueError(f"Unknown score matching type: {type}")

  def x_data_regression(self, model, x_start, timesteps, gaussian_noise):
    x_t = self.q_sample(x_start, timesteps, gaussian_noise)
    pred_x0 = model(x_t, timesteps)
    return F.mse_loss(pred_x0, x_start, reduction = "mean")

  def eps_regression(self, model, x_start, timesteps, gaussian_noise):
    x_t = self.q_sample(x_start, timesteps, gaussian_noise)
    pred_noise = model(x_t, timesteps)
    return F.mse_loss(pred_noise, gaussian_noise, reduction = "mean")

  """
  The objective computation as in EDM (https://arxiv.org/pdf/2206.00364)
  """
  def euclidating_regression(self, model, x_start, timesteps, gaussian_noise):
    pass

  '''
  ===============================================
    Samplers
  ===============================================
  '''

  def sampling_timesteps(self, num_sampling_steps, device):
    """
    num_sampling_steps integer timesteps from 0 to T - 1 (both included), increasing.
    """
    ts = np.unique(np.linspace(0, self.num_timesteps - 1, num_sampling_steps).round().astype(np.int64))
    return torch.tensor(ts, device = device, dtype = torch.long)

  @torch.no_grad()
  def ddim_sampling(
    self,
    model,
    shape,
    condition = None,
    num_sampling_steps = 50,
    device = "cuda",
    clipping = True,
    lower_clip = -2.,
    upper_clip = 2.,
    eta = 0.0,
  ):
    """
    Sample from the model using DDIM
    :param model : the denoising model
    :param shape : the shape of the samples to generate
    :param condition : optional condition for conditional generation
    :param clipping, lower_clip, upper_clip : clip the predicted x_0 to [lower_clip, upper_clip]
    :param eta : 0.0 = deterministic DDIM sampling, 1.0 = stochastic DDPM-like sampling
    :return : (samples, trajectories of shape [num_steps + 1, *shape]), the trajectory runs from noise to data

    x_{t - 1} = sqrt(alpha_bar_{t - 1}) * pred_x0_{\theta} + sqrt(1 - alpha_bar_{t - 1} - sigma_t ^ 2) * eps_{\theta} +
    sigma_t * z, z ~ N(0, I),  sigma_t = eta * sqrt((1 - alpha_bar_{t - 1}) / (1 - alpha_bar_t)) * sqrt(1 - alpha_bar_t / alpha_bar_{t - 1})

    For ODE sampling, ignore sigma_t, i.e. sigma_t = 0 for all t. The last step goes to alpha_bar = 1, i.e. x = pred_x0.
    """
    timesteps = self.sampling_timesteps(num_sampling_steps, device)
    x = torch.randn(shape, device = device)
    trajectories = [x]
    for i in reversed(range(len(timesteps))):
      t_tensor = torch.full((shape[0], ), int(timesteps[i]), device = device, dtype = torch.long)
      alpha_t_curr, sigma_t_curr = self.alpha_sigma(t_tensor, shape)
      out = self.model_output(model, x, t_tensor, condition)
      pred_eps, pred_x0 = self.predict_eps_x0(out, x, alpha_t_curr, sigma_t_curr, clipping, lower_clip, upper_clip)

      if i > 0:
        t_next_tensor = torch.full((shape[0], ), int(timesteps[i - 1]), device = device, dtype = torch.long)
        alpha_t_next, sigma_t_next = self.alpha_sigma(t_next_tensor, shape)
      else:
        # final step : t = 0 -> clean data, alpha_bar = 1
        alpha_t_next, sigma_t_next = torch.ones_like(alpha_t_curr), torch.zeros_like(sigma_t_curr)

      ddim_sigma = eta * (sigma_t_next / sigma_t_curr) * (1 - (alpha_t_curr / alpha_t_next) ** 2).clamp(min = 0).sqrt()
      x = alpha_t_next * pred_x0 + (sigma_t_next ** 2 - ddim_sigma ** 2).clamp(min = 0).sqrt() * pred_eps
      if eta > 0 and i > 0:
        x = x + ddim_sigma * torch.randn_like(x)
      trajectories.append(x)
    return x, torch.stack(trajectories, dim = 0)

  @torch.no_grad()
  def v_field(
    self,
    model,
    x_in,
    t_in,
    condition = None,
    device = "cuda"
  ):
    """
    Compute the vector field of the probability flow ODE. Works for every parameterisation (obj).
    :param model : the denoising model
    :param x_in : the input sample
    :param t_in : the time step, a (B, ) tensor, long or float, in index units [0, T - 1]
    :param condition : optional condition for conditional generation
    :return : vector field f(x, t) = dx / dt with t in index units

    DiffusionODE, dX_t = f(X_t, t) dt = -0.5 * beta(t) * (X_t + score(X_t, t)) dt
    With the score_fn parameterisation the model outputs sigma_t ^ 2 * score, so score = out / sigma_t ^ 2 = -eps / sigma_t.
    beta(t) is the continuous rate in index units (~ the per-step beta), so dt is measured in steps, not in [0, 1].
    If clipping is on, x_0 is clipped (not the drift) and the score is rebuilt from the clipped x_0.
    """
    alpha_t, sigma_t = self.alpha_sigma(t_in, x_in.shape)
    out = self.model_output(model, x_in, t_in, condition)
    eps, _ = self.predict_eps_x0(out, x_in, alpha_t, sigma_t)
    score = -eps / sigma_t
    beta_t = self.continuous_beta(t_in, x_in.shape)
    return -0.5 * beta_t * (x_in + score)

  # Butcher tableaus (c, A, b) of the explicit Runge-Kutta methods used below.
  RK_TABLEAUS = {
    1 : ([0.], [[]], [1.]),                                                  # Euler
    2 : ([0., 1.], [[], [1.]], [1 / 2, 1 / 2]),                              # Heun (explicit trapezoid)
    3 : ([0., 1 / 3, 2 / 3], [[], [1 / 3], [0., 2 / 3]], [1 / 4, 0., 3 / 4]),  # Heun's third-order method
    4 : ([0., 1 / 3, 2 / 3, 1.], [[], [1 / 3], [-1 / 3, 1.], [1., -1., 1.]], [1 / 8, 3 / 8, 3 / 8, 1 / 8]),  # RK4, 3/8 rule
  }

  @torch.no_grad()
  def probability_flow_ode_sampling(
    self,
    model,
    shape,
    condition = None,
    device = "cuda",
    num_sampling_steps = 50,
    order = 2,
    denoise_final = True,
  ):
    """
    Fixed-step Runge-Kutta solver for the probability flow ODE, integrating from t = T - 1 (noise) down to t = 0.
    :param model : the denoising model
    :param num_sampling_steps : number of ODE steps (each costs `order` network evaluations)
    :param order : 1 = Euler, 2 = Heun, 3 = Heun's third order, 4 = RK4 (3/8 rule)
    :param denoise_final : after reaching t = 0, replace x by the predicted x_0 (removes the last sigma_0 of noise)
    :return : (samples, trajectories of shape [num_steps + 1 (+1), *shape]), the trajectory runs from noise to data

    The intermediate RK stages sit at fractional t, so the schedule is evaluated in continuous time
    (see alpha_sigma / continuous_beta). The model gets float t if continuous_time_model, else the rounded t.
    """
    if order not in self.RK_TABLEAUS:
      raise NotImplementedError('Order higher than 4 is inefficient, the trade off for having fewer sampling steps is not actually worth it')
    c, A, b = self.RK_TABLEAUS[order]

    timesteps = torch.linspace(self.num_timesteps - 1, 0, num_sampling_steps + 1, device = device, dtype = torch.float64)
    x = torch.randn(shape, device = device)
    trajectories = [x]
    for i in range(num_sampling_steps):
      t, t_next = timesteps[i], timesteps[i + 1]
      dt = float(t_next - t) # negative : we go backwards in time
      # the score is very stiff right next to t = 0, so the last step is plain Euler (as in EDM)
      c_i, A_i, b_i_ = (c, A, b) if i < num_sampling_steps - 1 else self.RK_TABLEAUS[1]
      ks = []
      for stage in range(len(c_i)):
        x_stage = x
        for j, a_ij in enumerate(A_i[stage]):
          if a_ij != 0.:
            x_stage = x_stage + dt * a_ij * ks[j]
        t_stage = torch.full((shape[0], ), float(t + c_i[stage] * dt), device = device, dtype = torch.float64)
        ks.append(self.v_field(model, x_stage, t_stage, condition, device))
      x = x + dt * sum(b_i * k_i for b_i, k_i in zip(b_i_, ks) if b_i != 0.)
      trajectories.append(x)

    if denoise_final:
      t0 = torch.zeros((shape[0], ), device = device, dtype = torch.float64)
      alpha_0, sigma_0 = self.alpha_sigma(t0, shape)
      _, x = self.predict_eps_x0(self.model_output(model, x, t0, condition), x, alpha_0, sigma_0)
      trajectories.append(x)
    return x, torch.stack(trajectories, dim = 0)
