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
from GaussianDiffusion import *

'''
Variance Preserving and Variance Exploding Diffusion as in (Yang Song et al 2021 Generative Modeling by Solving SDE)
'''

class VPEGaussianDiffusion(GaussianDiffusion):
  sigma_data = torch.tensor([[0.5]])
  c_noise_scale = 1.
  net_type = 'unet'

  ''' 
  ============================================================
  Euclidating Diffusion Model (continuous time, t in [eps, 1])
  ============================================================
  '''

  def get_sigma_data(self, x_dim, device):
    """
    sigma_data reshaped so it broadcasts against the data.
    :param x_dim : number of dimensions of the data, 2 for (B, D), 4 for (B, C, H, W)
    :param device : device of the returned tensor
    :return : float32 tensor of shape (1,) * x_dim if sigma_data has one value, (1, D) for (B, D) data, 
      or (1, C, 1, 1) for one value per channel of images
    """
    sigma_data = torch.as_tensor(self.sigma_data, dtype = torch.float32, device = device).reshape(-1)
    if sigma_data.numel() == 1:
      return sigma_data.view((1,) * x_dim)
    return sigma_data.view((1, -1) + (1,) * (x_dim - 2))

  @torch.no_grad()
  def get_edm_out(self, model, x_in, noise_in, condition = None):
    """
    EDM denoiser D(x; sigma) = c_skip * x + c_out * F(c_in * x, c_noise), x = x_0 + sigma * eps. 
    :param model : the network F, called through model_output (so cfg_scale applies when a condition is given)
    :param x_in : noisy data x, tensor of shape (B, D) or (B, C, H, W)
    :param noise_in : sigma, a python float or a tensor with 1 or B entries
    :param condition : optional condition passed to the network
    :return : (D(x; sigma), raw network output F), both with the shape of x_in
    """
    if self.net_type == 'karras_net':
      batch_size = x_in.shape[0]
      sigma = torch.as_tensor(noise_in, dtype = torch.float32, device = x_in.device).reshape(-1)
      sigma = sigma.expand(batch_size) if sigma.numel() == 1 else sigma   # (B,)
      D_x = model(x_in, sigma, condition)
      sigma_x = sigma.view((batch_size,) + (1,) * (x_in.dim() - 1))   
      sigma_data = self.get_sigma_data(x_dim = x_in.dim(), device = x_in.device)
      c_out = (sigma_x * sigma_data) / torch.sqrt(sigma_x ** 2 + sigma_data ** 2)
      c_skip = sigma_data ** 2 / (sigma_x ** 2 + sigma_data ** 2)
      F_x = (D_x - c_skip * x_in) / (c_out + 1e-6)       
      return D_x, F_x.clip(-10000, 10000)
    else:
      batch_size = x_in.shape[0]
      sigma = torch.as_tensor(noise_in, dtype = torch.float32, device = x_in.device).reshape(-1)
      sigma = sigma.expand(batch_size) if sigma.numel() == 1 else sigma   # (B,)
      sigma_x = sigma.view((batch_size,) + (1,) * (x_in.dim() - 1))   
      sigma_data = self.get_sigma_data(x_dim = x_in.dim(), device = x_in.device)

      c_in = 1 / torch.sqrt(sigma_x ** 2 + sigma_data ** 2)
      c_out = (sigma_x * sigma_data) / torch.sqrt(sigma_x ** 2 + sigma_data ** 2)
      c_skip = sigma_data ** 2 / (sigma_x ** 2 + sigma_data ** 2)
      c_noise = 0.25 * torch.log(sigma_x if x_in.dim() == 2 else sigma) * self.c_noise_scale
      
      
      out = self.model_output(model, c_in * x_in.float(), c_noise, condition)
    # print(out.mean(), out.std(), (c_in * x_in.float()).mean(), )
      return c_skip * x_in + c_out * out, out 

  def get_sigma_schedule(
    self, 
    num_diffusion_steps, 
    discretization = 'edm', 
    schedule = 'linear', 
    scaling = 'none', 
    sigma_min = None, 
    sigma_max = None, 
    epsilon_s = 1e-3, 
    rho = 7., 
  ):
    """
    Noise levels and time functions of Table 1 in Karras et al 2022, shared by variance_sampler and fast_variance_sampler.
    :param num_diffusion_steps : number of noise levels N
    :param discretization : 'vp', 've' or 'edm', how the noise levels sigma_i are spaced
    :param schedule : sigma(t), 'vp', 've' or 'linear' (sigma(t) = t)
    :param scaling : s(t), 'vp' (s(t) = 1 / sqrt(1 + sigma(t)^2)) or 'none'
    :param sigma_min : smallest noise level, None = the default of the discretization
    :param sigma_max : largest noise level, None = the default of the discretization
    :param epsilon_s : smallest t of the vp discretization
    :param rho : exponent of the edm discretization
    :return : dict {   
      sigma_steps (float64 tensor (N,), decreasing from sigma_max to sigma_min), 
      sigma_min, sigma_max (floats), 
      sigma, sigma_prime, sigma_inv, s, s_prime (functions of t)
    } 
    """
    assert discretization in ['vp', 've', 'edm']
    assert schedule in ['vp', 've', 'linear']
    assert scaling in ['vp', 'none']
    as_t = lambda t : torch.as_tensor(t, dtype = torch.float64)

    vp_sigma = lambda beta_dist, beta_min : lambda t : (torch.exp(0.5 * beta_dist * as_t(t) ** 2 + beta_min * as_t(t)) - 1).sqrt()
    vp_sigma_prime = lambda beta_dist, beta_min : lambda t : 0.5 * (beta_dist * as_t(t) + beta_min) * (vp_sigma(beta_dist, beta_min)(t) ** 2 + 1) / vp_sigma(beta_dist, beta_min)(t)
    vp_sigma_inv = lambda beta_dist, beta_min : lambda sigma : ((beta_min ** 2 + 2 * beta_dist * (as_t(sigma) ** 2 + 1).log()).sqrt() - beta_min) / beta_dist

    ve_sigma = lambda t : as_t(t).sqrt()
    ve_sigma_prime = lambda t : 0.5 / as_t(t).sqrt()
    ve_sigma_inv = lambda sigma : as_t(sigma) ** 2

    if sigma_min is None:
      vp_def = float(vp_sigma(beta_dist = 19.9, beta_min = 0.1)(t = epsilon_s))
      sigma_min = {'vp' : vp_def, 've' : 0.02, 'edm' : 0.002}[discretization]
    if sigma_max is None:
      vp_def = float(vp_sigma(beta_dist = 19.9, beta_min = 0.1)(t = 1.))
      sigma_max = {'vp' : vp_def, 've' : 100., 'edm' : 80.}[discretization]

    # beta_d and beta_min chosen so that sigma(epsilon_s) = sigma_min and sigma(1) = sigma_max
    beta_dist = 2 * (np.log(sigma_min ** 2 + 1) / epsilon_s - np.log(sigma_max ** 2 + 1)) / (epsilon_s - 1)
    beta_min = np.log(sigma_max ** 2 + 1) - 0.5 * beta_dist

    # sigma_i, decreasing from sigma_max to sigma_min
    step_indices = torch.arange(num_diffusion_steps, dtype = torch.float64)
    last = max(num_diffusion_steps - 1, 1)
    if discretization == 'vp':
      orig_t_steps = 1 + step_indices / last * (epsilon_s - 1)
      sigma_steps = vp_sigma(beta_dist, beta_min)(orig_t_steps)
    elif discretization == 've':
      orig_t_steps = (sigma_max ** 2) * ((sigma_min ** 2 / sigma_max ** 2) ** (step_indices / last))
      sigma_steps = ve_sigma(orig_t_steps)
    else:
      sigma_steps = (sigma_max ** (1 / rho) + step_indices / last * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho

    # noise schedule sigma(t)
    if schedule == 'vp':
      sigma = vp_sigma(beta_dist, beta_min)
      sigma_prime = vp_sigma_prime(beta_dist, beta_min)
      sigma_inv = vp_sigma_inv(beta_dist, beta_min)
    elif schedule == 've':
      sigma = ve_sigma
      sigma_prime = ve_sigma_prime
      sigma_inv = ve_sigma_inv
    else:
      sigma = lambda t : as_t(t)
      sigma_prime = lambda t : 1.
      sigma_inv = lambda sigma : as_t(sigma)

    # scaling schedule s(t)
    if scaling == 'vp':
      s = lambda t : 1 / (1 + sigma(t) ** 2).sqrt()
      s_prime = lambda t : -sigma(t) * sigma_prime(t) * (s(t) ** 3)
    else:
      s = lambda t : 1.
      s_prime = lambda t : 0.

    return dict(
      sigma_steps = sigma_steps, 
      sigma_min = sigma_min, 
      sigma_max = sigma_max, 
      sigma = sigma, 
      sigma_prime = sigma_prime, 
      sigma_inv = sigma_inv, 
      s = s, 
      s_prime = s_prime,
    )

  """
  VP & VE sampler based on EDM (Algorithm 1 / Table 1 of Karras et al 2022)
    discretization : 'vp', 've' or 'edm' (rho = 7)
    schedule : 'vp', 've' or 'linear' (sigma(t) = t)
    scaling  : 'vp' (s(t) = 1 / sqrt(1 + sigma(t)^2)) or 'none'
  """
  @torch.no_grad()
  def variance_sampler(
    self,
    model,
    shape,
    num_diffusion_steps,
    device = 'cuda',
    solver_order = 2,
    discretization = 'edm',
    schedule = 'linear',
    scaling = 'none',
    sigma_min = None,
    sigma_max = None,
    epsilon_s = 1e-3,
    rho = 7.,
    condition = None,
    gaussian_noise = None,
  ):
    """
    Deterministic Euler / Heun sampler of the probability flow ODE,
      dx/dt = (sigma'/sigma + s'/s) x - (sigma' s / sigma) D(x / s; sigma)
    :param model : the network
    :param shape : shape of the samples, (B, D) or (B, C, H, W)
    :param num_diffusion_steps : number of noise levels N
    :param device : where to sample
    :param solver_order : 1 (Euler) or 2 (Heun)
    :param discretization : 'vp', 've' or 'edm'
    :param schedule : 'vp', 've' or 'linear'
    :param scaling : 'vp' or 'none'
    :param sigma_min : smallest noise level, None = the default of the discretization
    :param sigma_max : largest noise level, None = the default of the discretization
    :param epsilon_s : smallest t of the vp discretization
    :param rho : exponent of the edm discretization
    :param condition : optional condition passed to the network
    :param gaussian_noise : optional N(0, I) noise of shape `shape` to start from (e.g. to compare samplers on the same noise), None = drawn here
    :return : (samples of shape `shape`, trajectories of shape [N + 1, *shape] from noise to data)
    """
    assert solver_order in [1, 2]

    schedule_fns = self.get_sigma_schedule(
      num_diffusion_steps = num_diffusion_steps, 
      discretization = discretization, 
      schedule = schedule, 
      scaling = scaling, 
      sigma_min = sigma_min, 
      sigma_max = sigma_max, 
      epsilon_s = epsilon_s, 
      rho = rho, 
    )
    sigma, sigma_prime, sigma_inv = schedule_fns['sigma'], schedule_fns['sigma_prime'], schedule_fns['sigma_inv']
    s, s_prime = schedule_fns['s'], schedule_fns['s_prime']

    time_steps = sigma_inv(schedule_fns['sigma_steps'])
    time_steps = torch.cat([time_steps, torch.zeros_like(time_steps[:1])]) # t_N = 0
    def drift(x, t):
      """
      :param x : current sample
      :param t : current time
      :return : dx/dt, same shape as x
      """
      
      D = self.get_edm_out(model, x / float(s(t)), float(sigma(t)), condition)[0]
      return (float(sigma_prime(t) / sigma(t)) + float(s_prime(t) / s(t))) * x - float(sigma_prime(t) * s(t) / sigma(t)) * D

    if gaussian_noise is None:
      gaussian_noise = torch.randn(shape, device = device)
     
    x_next = gaussian_noise.to(device) * float(sigma(time_steps[0])) * float(s(time_steps[0]))
    trajectories = [x_next]
    for i, (t_curr, t_next) in enumerate(zip(time_steps[:-1], time_steps[1:])):
      x_curr = x_next
      h = float(t_next - t_curr)
      d_i = drift(x_curr, t_curr)
      x_next = x_curr + h * d_i
      if solver_order == 2 and i < num_diffusion_steps - 1:  
        x_next = x_curr + h * (0.5 * d_i + 0.5 * drift(x_next, t_next))
      trajectories.append(x_next)

    return x_next, torch.stack(trajectories, dim = 0)
    
  def get_radian_noise_scale(self, sigma_min, sigma_max, num_diffusion_steps, sigma_scale, device, rho = 7.0):
    sd = float(torch.as_tensor(self.sigma_data, dtype = torch.float64).mean())
    w_max, w_min = math.atan(sigma_max / sd), math.atan(sigma_min / sd)
    i = torch.arange(num_diffusion_steps, dtype = torch.float64) / max(num_diffusion_steps - 1, 1)
    w = (w_max ** (1 / rho) + i * (w_min ** (1 / rho) - w_max ** (1 / rho))) ** rho
    return (torch.tan(w) * sd).to(device)
   

  @torch.no_grad() 
  def fast_variance_multistep_update(
    self, 
    z_in, 
    model_prev_list, 
    sigma_prev_list, 
    sigma_t,  
    omega_fn, 
    solver_order, 
    centroid, 
  ): 
    """
    Multistep solver for fast edm sampler, the aim is to increase number of sampling steps with the same NFEs 
    :param z_in: a pytorch tensor. The initial value at sigma(s) 
    :param model_prev_list : a list of pytorch tensor. The previously computedd model values 
    :param sigma_t : a list of pytorch tensor. The previous times, each time has the shape (1, )
    :param sigma_t : a pytorch tensor, the ending time, with the shape (1, )
    :param omega_fn : mapping from sigma space to omega space 
    :param solver_order : the order of the solver 
    :param centroid : discritization using centroid ? 
    :returns: 
      x_t a pytorch tensor. the approximated solution at sigma(t)  
    """
    
    if solver_order == 1: 
      model_prev = model_prev_list[-1] 
      sigma_prev = sigma_prev_list[-1] 
      omega_prev = omega_fn(sigma_prev)
      omega_t = omega_fn(sigma_t) 
      delta = omega_prev - omega_t 
      F_1 = (model_prev - z_in * torch.cos(omega_prev)) / torch.sin(omega_prev)
      return torch.cos(delta) * z_in + torch.sin(delta) * F_1 

    elif solver_order == 2: 
      model_prev_a, model_prev_b = model_prev_list[-2], model_prev_list[-1] 
      sigma_prev_a, sigma_prev_b = sigma_prev_list[-2], sigma_prev_list[-1]

      omega_prev_a = omega_fn(sigma_prev_a) 
      omega_prev_b = omega_fn(sigma_prev_b) 
      omega_t = omega_fn(sigma_t)
      delta_curr = omega_prev_b - omega_t 
      delta_prev = omega_prev_a - omega_prev_b

      if not centroid :
        ratio = delta_prev / delta_curr 
        D_1 = (0.5 / ratio) * (model_prev_b - model_prev_a) + model_prev_b
      else : 
        M_0 = 1 / torch.tan(omega_t) - 1 / torch.tan(omega_prev_b)
        M_1 = torch.log(torch.sin(omega_prev_b) / torch.sin(omega_t)) - delta_curr / torch.tan(omega_t)
        D_1 = -M_1 / M_0 / delta_prev * (model_prev_b - model_prev_a) + model_prev_b 

      F_1 = (D_1 - z_in * torch.cos(omega_prev_b)) / torch.sin(omega_prev_b)
      return torch.cos(delta_curr) * z_in + torch.sin(delta_curr) * F_1
    elif solver_order == 3: 
      model_prev_a, model_prev_b, model_prev_c = model_prev_list[-3], model_prev_list[-2], model_prev_list[-1]
      sigma_prev_a, sigma_prev_b, sigma_prev_c = sigma_prev_list[-3], sigma_prev_list[-2], sigma_prev_list[-1]
      omega_prev_a, omega_prev_b, omega_prev_c = omega_fn(sigma_prev_a), omega_fn(sigma_prev_b), omega_fn(sigma_prev_c)
      omega_t = omega_fn(sigma_t)
      delta_curr = omega_prev_c - omega_t

      mid_ab = (omega_prev_a + omega_prev_b) * 0.5
      mid_bc = (omega_prev_b + omega_prev_c) * 0.5
      deriv_mid_ab = (model_prev_a - model_prev_b) / (omega_prev_a - omega_prev_b)
      deriv_mid_bc = (model_prev_b - model_prev_c) / (omega_prev_b - omega_prev_c)

      double_deriv_c = (deriv_mid_ab - deriv_mid_bc) / (mid_ab - mid_bc)
      deriv_c = deriv_mid_bc + (omega_prev_c - mid_bc) * double_deriv_c
      
      M_0 = 1 / torch.tan(omega_t) - 1 / torch.tan(omega_prev_c)
      M_1 = torch.log(torch.sin(omega_prev_c) / torch.sin(omega_t)) - delta_curr / torch.tan(omega_t)
      m1 = M_1 / M_0
      m2 = m1 ** 2 + delta_curr ** 2 / 12.
      D_1 = model_prev_c + m1 * deriv_c + 0.5 * m2 * double_deriv_c
      F_1 = (D_1 - z_in * torch.cos(omega_prev_c)) / torch.sin(omega_prev_c)
      return torch.cos(delta_curr) * z_in + torch.sin(delta_curr) * F_1

    else: 
      raise ValueError("Solver Order other than {1, 2, 3} is not implemented for now")


  @torch.no_grad() 
  def fast_variance_sampler( 
    self,
    model,
    shape, 
    num_diffusion_steps,
    multistep = False,  
    corrector = False, 
    centroid = False, 
    device = 'cuda', 
    solver_order = 2,
    radian_space = True, 
    discretization = 'edm',
    schedule = 'linear',
    scaling = 'none',
    sigma_min = None,
    sigma_max = None,
    epsilon_s = 1e-3,
    rho = 7.,
    condition = None,
    gaussian_noise = None,
  ): 
    """
    Runge-Kutta sampler in omega space. With z = x / phi(sigma), phi(sigma) = sqrt(sigma^2 + sigma_data^2) and 
    omega = arctan(sigma / sigma_data), the probability flow ODE becomes dz/domega = -F(c_in * x, c_noise).
    :param model : the network
    :param shape : shape of the samples, (B, D) or (B, C, H, W)
    :param num_diffusion_steps : number of noise levels N
    :param device : where to sample
    :param solver_order : 1 to 4, order of the explicit Runge-Kutta method (RK_TABLEAUS)
    :param radian_space : space the noise levels uniformly in omega instead of with the discretization
    :param discretization : 'vp', 've' or 'edm'
    :param schedule : 'vp', 've' or 'linear'
    :param scaling : 'vp' or 'none', only applied to the returned trajectory
    :param sigma_min : smallest noise level, None = the default of the discretization
    :param sigma_max : largest noise level, None = the default of the discretization
    :param epsilon_s : smallest t of the vp discretization
    :param rho : exponent of the edm discretization
    :param condition : optional condition passed to the network
    :param gaussian_noise : optional N(0, I) noise of shape `shape` to start from, None = drawn here
    :param corrector : using predictor-corrector ODE ?
    :return : (samples of shape `shape`, trajectories of shape [N + 1, *shape] from noise to data)

    """
    schedule_fns = self.get_sigma_schedule(
      num_diffusion_steps = num_diffusion_steps, 
      discretization = discretization, 
      schedule = schedule, 
      scaling = scaling, 
      sigma_min = sigma_min, 
      sigma_max = sigma_max, 
      epsilon_s = epsilon_s, 
      rho = rho, 
    )
    sigma, sigma_inv, s = schedule_fns['sigma'], schedule_fns['sigma_inv'], schedule_fns['s']

    if radian_space:
      sigma_steps = self.get_radian_noise_scale(
        sigma_min = schedule_fns['sigma_min'], 
        sigma_max = schedule_fns['sigma_max'],
        num_diffusion_steps = num_diffusion_steps, 
        sigma_scale = None,
        rho = rho,  
        device = 'cpu'
      )
    else:
      sigma_steps = schedule_fns['sigma_steps']
    sigma_steps = torch.cat([sigma_steps.cpu(), torch.zeros(1, dtype = torch.float64)])  # end at sigma = 0
    time_steps = sigma_inv(sigma_steps)

    def drift(x, sigma_t):
      return self.get_edm_out(model, x.float(), float(sigma_t), condition)[1].double()
     
    sigma_data = self.get_sigma_data(x_dim = len(shape), device = device).double()
    omega_fn = lambda sigma : torch.atan(sigma / sigma_data)
    inv_omega_fn = lambda omega : torch.tan(omega) * sigma_data 
    phi_fn = lambda sigma : torch.sqrt(sigma ** 2 + sigma_data ** 2)

  

    sigma_start = float(sigma_steps[0])
    omega_max = omega_fn(sigma_start)
    if gaussian_noise is None:
      gaussian_noise = torch.randn(shape, device = device)
    z = gaussian_noise.to(device).double() * sigma_start / phi_fn(sigma_start)
    trajectories = [(z * phi_fn(sigma_start) * float(s(time_steps[0]))).float()]
    n = len(sigma_steps) - 1
    if multistep == False:
      assert solver_order in [1, 2], "For single step solver, order at least 3 is not worth it"
      if solver_order == 1: 
        for i in range(n):
          sigma_t, sigma_s = float(sigma_steps[i]), float(sigma_steps[i + 1])
          delta = omega_fn(sigma_t) - omega_fn(sigma_s)          
          F_t = drift(z * phi_fn(sigma_t), sigma_t)
          z = torch.cos(delta) * z + torch.sin(delta) * F_t  # exact step for constant D (= DDIM)
          trajectories.append((z * phi_fn(sigma_s) * float(s(time_steps[i + 1]))).float())
      elif solver_order == 2:
        if multistep == False:
          ## Singlestep solver
          for i in range(n):
            sigma_t, sigma_s = float(sigma_steps[i]), float(sigma_steps[i + 1])
            omega_t, omega_s = omega_fn(sigma_t), omega_fn(sigma_s)
            delta = omega_t - omega_s
            F_t = drift(z * phi_fn(sigma_t), sigma_t)
            if i == n - 1:                       
              z = torch.cos(delta) * z + torch.sin(delta) * F_t
            else:
              if not centroid:
                omega_mid = 0.5 * (omega_t + omega_s)
              else:
                M_0 = 1 / torch.tan(omega_s) - 1 / torch.tan(omega_t)
                M_1 = torch.log(torch.sin(omega_t) / torch.sin(omega_s)) - delta / torch.tan(omega_s)
                omega_mid = omega_t + M_1 / M_0
              d_mid = omega_t - omega_mid
              z_mid = torch.cos(d_mid) * z + torch.sin(d_mid) * F_t
              sigma_mid = inv_omega_fn(omega_mid)
              A_mid = torch.cos(omega_mid) * z_mid + torch.sin(omega_mid) * drift(z_mid * phi_fn(sigma_mid), sigma_mid)
              F_tilde = (A_mid - torch.cos(omega_t) * z) / torch.sin(omega_t)
              z = torch.cos(delta) * z + torch.sin(delta) * F_tilde
            trajectories.append((z * phi_fn(sigma_s) * float(s(time_steps[i + 1]))).float())
    else:
        assert solver_order in [2, 3], "For multistep solver, order need to be at least 2"
        assert centroid or solver_order < 3, "order 3 needs centroid = True"
        ## Multistep solver
        model_prev_list = [torch.cos(omega_max) * z + torch.sin(omega_max) * drift(z * phi_fn(sigma_max), sigma_max)] # Storing D_theta / sigma_data defined in Karras paper  
        sigma_prev_list = [sigma_max]
    
        for i in range(1, solver_order): 
          sigma = sigma_steps[i] 
          z = self.fast_variance_multistep_update(
            z_in = z, 
            model_prev_list = model_prev_list, 
            sigma_prev_list = sigma_prev_list, 
            sigma_t = sigma, 
            omega_fn = omega_fn, 
            solver_order = i, 
            centroid = centroid, 
          )
          trajectories.append((z * phi_fn(sigma) * float(s(time_steps[i]))).float())
          omega = omega_fn(sigma) 
          model_prev_list.append(torch.cos(omega) * z + torch.sin(omega) * drift(z * phi_fn(sigma), sigma)) 
          sigma_prev_list.append(sigma)
        
        for i in range(solver_order, n + 1):
          sigma_s = float(sigma_steps[i])
          omega_s = omega_fn(sigma_s)
          z_prev = z 
          if i == n:                       
            z = model_prev_list[-1]
          else:
            z = self.fast_variance_multistep_update(
              z_in = z, 
              model_prev_list = model_prev_list, 
              sigma_prev_list = sigma_prev_list, 
              sigma_t = sigma_s, 
              omega_fn = omega_fn, 
              solver_order = solver_order, 
              centroid = centroid, 
            ) 
           
            for j in range(solver_order - 1): 
              sigma_prev_list[j] = sigma_prev_list[j + 1] 
              model_prev_list[j] = model_prev_list[j + 1]
            
            sigma_prev_list[-1] = sigma_s
            model_prev_list[-1] = torch.cos(omega_s) * z + torch.sin(omega_s) * drift(z * phi_fn(sigma_s), sigma_s) 
            
          if corrector and i < n:
            if solver_order == 2:  
              model_prev_a, model_prev_b = model_prev_list[-2], model_prev_list[-1]
              sigma_prev_a, sigma_prev_b = sigma_prev_list[-2], sigma_prev_list[-1]
              omega_prev_a, omega_prev_b = omega_fn(sigma_prev_a), omega_fn(sigma_prev_b)
              delta = omega_prev_a - omega_prev_b
              if not centroid : 
                D_corr = 0.5 * (model_prev_b - model_prev_a) + model_prev_a
              else: 
                M_0 = 1 / torch.tan(omega_prev_b) - 1 / torch.tan(omega_prev_a)
                M_1 = torch.log(torch.sin(omega_prev_a) / torch.sin(omega_prev_b)) - delta / torch.tan(omega_prev_b)
                D_corr = -M_1 / M_0 / delta * (model_prev_b - model_prev_a) + model_prev_a
              F_corr = (D_corr - torch.cos(omega_prev_a) * z_prev) / torch.sin(omega_prev_a) 
              z = torch.cos(delta) * z_prev + torch.sin(delta) * F_corr

            elif solver_order == 3: 
              model_prev_a, model_prev_b, model_prev_c = model_prev_list[-3], model_prev_list[-2], model_prev_list[-1] 
              sigma_prev_a, sigma_prev_b, sigma_prev_c = sigma_prev_list[-3], sigma_prev_list[-2], sigma_prev_list[-1] 
              omega_prev_a, omega_prev_b, omega_prev_c = omega_fn(sigma_prev_a), omega_fn(sigma_prev_b), omega_fn(sigma_prev_c) 
              mid_ab = (omega_prev_a + omega_prev_b) * 0.5
              mid_bc = (omega_prev_b + omega_prev_c) * 0.5
              deriv_mid_ab = (model_prev_a - model_prev_b) / (omega_prev_a - omega_prev_b)
              deriv_mid_bc = (model_prev_b - model_prev_c) / (omega_prev_b - omega_prev_c)

              double_deriv = (deriv_mid_ab - deriv_mid_bc) / (mid_ab - mid_bc)
              deriv_b = deriv_mid_bc + (omega_prev_b - mid_bc) * double_deriv

              delta = omega_prev_b - omega_prev_c
              M_0 = 1 / torch.tan(omega_prev_c) - 1 / torch.tan(omega_prev_b)
              M_1 = torch.log(torch.sin(omega_prev_b) / torch.sin(omega_prev_c)) - delta / torch.tan(omega_prev_c)
              m1 = M_1 / M_0
              m2 = m1 ** 2 + delta ** 2 / 12.

              D_corr = model_prev_b + m1 * deriv_b + 0.5 * m2 * double_deriv
              F_corr = (D_corr - torch.cos(omega_prev_b) * z_prev) / torch.sin(omega_prev_b)
              z = torch.cos(delta) * z_prev + torch.sin(delta) * F_corr
          trajectories.append((z * phi_fn(sigma_s) * float(s(time_steps[i]))).float())

        

    x = (z * phi_fn(sigma_min)).float()
    return x, torch.stack(trajectories, dim = 0)

  '''
  =====================================================
    Variance Exploding (continuous time, t in [eps, 1])
  =====================================================
  '''
  def ve_alpha_sigma(self, t, broadcast_shape, log_sigma_min, log_sigma_max):
    """
    For variance exploding the drift f(x, t) is 0, so the exponent of the mean scale is 0 and alpha_t = 1, 
      x_t = x_0 + sigma_t * z,  log_sigma_t = log_sigma_min * (1 - t) + log_sigma_max * t
    :param t : (B, ) float tensor in [0, 1]
    :param broadcast_shape : shape of the data, e.g. (B, D) or (B, C, H, W)
    :param log_sigma_min : log of the smallest noise level (t = 0)
    :param log_sigma_max : log of the largest noise level (t = 1)
    :return : (alpha_t = 1, sigma_t) each broadcast to broadcast_shape
    """
    log_sigma_t = (1 - t.double()) * log_sigma_min + log_sigma_max * t.double()
    sigma_t = log_sigma_t.exp()
    sigma_t = sigma_t.float().view((-1,) + (1,) * (len(broadcast_shape) - 1)).expand(broadcast_shape)
    alpha_t = torch.ones_like(sigma_t)
    return alpha_t, sigma_t

  def ve_sample(self, x_data, timesteps, log_sigma_min, log_sigma_max):
    """
    Sample from q(x_t | x_0) = N(x_0, sigma_t^2 * I) for continuous t.
    :param x_data : clean data
    :param timesteps : (B, ) float tensor in [eps, 1]
    :param log_sigma_min : log of the smallest noise level (t = 0)
    :param log_sigma_max : log of the largest noise level (t = 1)
    :return : (x_t, noise), each with the shape of x_data
    """
    _, sigma_t = self.ve_alpha_sigma(timesteps, x_data.shape, log_sigma_min, log_sigma_max)
    noise = torch.randn_like(x_data)
    return x_data + sigma_t * noise, noise

  def ve_v_field(
    self,
    model,
    x_in,
    t_in,
    log_sigma_min,
    log_sigma_max,
    condition = None,
    clip = False,
    lower_clip = None,
    upper_clip = None,
  ):
    """
    Probability flow ODE drift for variance exploding, f = 0 and g(t)^2 = d sigma_t^2 / dt = 2 * (log_sigma_max - log_sigma_min) * sigma_t^2, 
    dx/dt = -0.5 * g(t)^2 * s(x, t) = -(log_sigma_max - log_sigma_min) * sigma_t^2 * s(x, t) = (log_sigma_max - log_sigma_min) * sigma_t * eps
    :param model : the network, called with t in [0...1]
    :param x_in : current sample
    :param t_in : (B, ) float tensor in [eps, 1]
    :param log_sigma_min : log of the smallest noise level (t = 0)
    :param log_sigma_max : log of the largest noise level (t = 1)
    :param condition : optional condition passed to the network
    :param clip : clip the predicted x_0 to [lower_clip, upper_clip]
    :param lower_clip : lower bound of the clipping
    :param upper_clip : upper bound of the clipping
    :return : dx/dt, same shape as x_in
    """
    alpha_t, sigma_t = self.ve_alpha_sigma(t_in, x_in.shape, log_sigma_min, log_sigma_max)

    out = self.model_output(model, x_in, t_in.float(), condition) 
    eps, _ = self.predict_eps_x0(out, x_in, alpha_t, sigma_t, clip, lower_clip, upper_clip)
    return (log_sigma_max - log_sigma_min) * sigma_t * eps

  @torch.no_grad()
  def ve_sampling(
    self,
    model,
    shape,
    log_sigma_min,
    log_sigma_max,
    condition = None,
    num_sampling_steps = 20,
    device = 'cuda',
    order = 2,
    epsilon_t = 1e-3,
    clipping = False,
    lower_clip = -20.,
    upper_clip = 20.,
    denoise_final = True,
  ):
    """
    Fixed-step Runge-Kutta solver for the VE probability flow ODE, from t = 1 (x ~ N(0, sigma_max^2 I)) down to t = epsilon_t.
    :param model : the network, predicting what self.obj says (eps, score_fn or x_data)
    :param shape : shape of the samples
    :param log_sigma_min : log of the smallest noise level (t = 0)
    :param log_sigma_max : log of the largest noise level (t = 1)
    :param condition : optional condition passed to the network
    :param num_sampling_steps : number of solver steps
    :param device : where to sample
    :param order : 1 to 4, order of the explicit Runge-Kutta method (RK_TABLEAUS)
    :param epsilon_t : the solver stops at t = epsilon_t
    :param clipping : clip the predicted x_0 while sampling
    :param lower_clip : lower bound of the clipping
    :param upper_clip : upper bound of the clipping
    :param denoise_final : replace the last sample by the predicted x_0 at t = epsilon_t
    :return : (samples of shape `shape`, trajectories of shape [num_steps + 1 (+1 if denoise_final), *shape]), noise to data
    """
    if order not in self.RK_TABLEAUS:
      raise NotImplementedError('Order higher than 4 is inefficient, the trade off for having fewer sampling steps is not actually worth it')
    c, A, b = self.RK_TABLEAUS[order]

    timesteps = torch.linspace(1., epsilon_t, num_sampling_steps + 1, device = device, dtype = torch.float64)
    x = math.exp(log_sigma_max) * torch.randn(shape, device = device) # p_1 ~ N(0, sigma_max^2 I)
    trajectories = [x]
    for i in range(num_sampling_steps):
      t, t_next = timesteps[i], timesteps[i + 1]
      dt = float(t_next - t) # negative : we go backwards in time
      c_i, A_i, b_i_ = (c, A, b) if i < num_sampling_steps - 1 else self.RK_TABLEAUS[1]
      ks = []
      for stage in range(len(c_i)):
        x_stage = x
        for j, a_ij in enumerate(A_i[stage]):
          if a_ij != 0.:
            x_stage = x_stage + dt * a_ij * ks[j]
        t_stage = torch.full((shape[0], ), float(t + c_i[stage] * dt), device = device, dtype = torch.float64)
        ks.append(self.ve_v_field(
          model,
          x_stage,
          t_stage,
          log_sigma_min,
          log_sigma_max,
          condition,
          clipping,
          lower_clip,
          upper_clip,
        ))
      x = x + dt * sum(b_i * k_i for b_i, k_i in zip(b_i_, ks) if b_i != 0.)
      trajectories.append(x)

    if denoise_final:
      t0 = torch.full((shape[0], ), epsilon_t, device = device, dtype = torch.float64)
      alpha_0, sigma_0 = self.ve_alpha_sigma(t0, shape, log_sigma_min, log_sigma_max)
      out = self.model_output(model, x, t0.float(), condition)
      _, x = self.predict_eps_x0(out, x, alpha_0, sigma_0, clipping, lower_clip, upper_clip)
      trajectories.append(x)
    return x, torch.stack(trajectories, dim = 0)

  '''
  ======================================================
    Variance Preserving (continuous time, t in [eps, 1])
  ======================================================
  '''
  def vp_alpha_sigma(self, t, broadcast_shape, beta_min, beta_dist):
    """
    alpha_t = sqrt(alpha_bar(t)) = exp(-0.25 * beta_dist * t^2 - 0.5 * beta_min * t), sigma_t = sqrt(1 - alpha_t^2)
    :param t : (B, ) float tensor in [0, 1]
    :param broadcast_shape : shape of the data, e.g. (B, D) or (B, C, H, W)
    :param beta_min : beta(0)
    :param beta_dist : beta(1) - beta(0), beta(t) = beta_min + beta_dist * t
    :return : (alpha_t, sigma_t) each broadcast to broadcast_shape
    """
    log_mean = -0.25 * t.double() ** 2 * beta_dist - 0.5 * t.double() * beta_min
    alpha_t = log_mean.exp()
    sigma_t = (-torch.expm1(2 * log_mean)).clamp(min = 1e-12).sqrt()
    view = (-1,) + (1,) * (len(broadcast_shape) - 1)
    return alpha_t.float().view(view).expand(broadcast_shape), sigma_t.float().view(view).expand(broadcast_shape)

  def vp_sample(self, x_data, timesteps, beta_min, beta_dist):
    """
    Sample from q(x_t | x_0) = N(alpha_t * x_0, sigma_t^2 * I) for continuous t.
    :param x_data : clean data
    :param timesteps : (B, ) float tensor in [eps, 1]
    :param beta_min : beta(0)
    :param beta_dist : beta(1) - beta(0), beta(t) = beta_min + beta_dist * t
    :return : (x_t, noise), each with the shape of x_data
    """
    alpha_t, sigma_t = self.vp_alpha_sigma(timesteps, x_data.shape, beta_min, beta_dist)
    noise = torch.randn_like(x_data)
    return alpha_t * x_data + sigma_t * noise, noise

  def vp_v_field(
    self,
    model,
    x_in,
    t_in,
    beta_min,
    beta_dist,
    condition = None,
    clip = False,
    lower_clip = None,
    upper_clip = None,
  ):
    """
    Probability flow ODE drift, dx/dt = -0.5 * beta(t) * (x + score), beta(t) = beta_min + beta_dist * t, t in [0, 1].
    :param model : the network, called with t in [0..1]
    :param x_in : current sample
    :param t_in : (B, ) float tensor in [eps, 1]
    :param beta_min : beta(0)
    :param beta_dist : beta(1) - beta(0), beta(t) = beta_min + beta_dist * t
    :param condition : optional condition passed to the network
    :param clip : clip the predicted x_0 to [lower_clip, upper_clip]
    :param lower_clip : lower bound of the clipping
    :param upper_clip : upper bound of the clipping
    :return : dx/dt, same shape as x_in
    """
    alpha_t, sigma_t = self.vp_alpha_sigma(t_in, x_in.shape, beta_min, beta_dist)
    out = self.model_output(model, x_in, t_in.float(), condition)   # same time scaling as training
    eps, _ = self.predict_eps_x0(out, x_in, alpha_t, sigma_t, clip, lower_clip, upper_clip)
    score = -eps / sigma_t
    beta_t = (beta_min + beta_dist * t_in.float()).view((-1,) + (1,) * (x_in.dim() - 1))
    return -0.5 * beta_t * (x_in + score)

  @torch.no_grad()
  def vp_sampling(
    self,
    model,
    shape,
    beta_min,
    beta_dist,
    condition = None,
    num_sampling_steps = 20,
    device = 'cuda',
    order = 2,
    epsilon_t = 1e-3,
    clipping = False,
    lower_clip = -20.,
    upper_clip = 20.,
    denoise_final = True,
  ):
    """
    Fixed-step Runge-Kutta solver for the VP probability flow ODE, from t = 1 (noise) down to t = epsilon_t.
    :param model : the network, predicting what self.obj says (eps, score_fn or x_data)
    :param shape : shape of the samples
    :param beta_min : beta(0)
    :param beta_dist : beta(1) - beta(0), beta(t) = beta_min + beta_dist * t
    :param condition : optional condition passed to the network
    :param num_sampling_steps : number of solver steps
    :param device : where to sample
    :param order : 1 to 4, order of the explicit Runge-Kutta method (RK_TABLEAUS)
    :param epsilon_t : the solver stops at t = epsilon_t
    :param clipping : clip the predicted x_0 while sampling
    :param lower_clip : lower bound of the clipping
    :param upper_clip : upper bound of the clipping
    :param denoise_final : replace the last sample by the predicted x_0 at t = epsilon_t
    :return : (samples of shape `shape`, trajectories of shape [num_steps + 1 (+1 if denoise_final), *shape]), noise to data
    """
    if order not in self.RK_TABLEAUS:
      raise NotImplementedError('Order higher than 4 is inefficient, the trade off for having fewer sampling steps is not actually worth it')
    c, A, b = self.RK_TABLEAUS[order]

    timesteps = torch.linspace(1., epsilon_t, num_sampling_steps + 1, device = device, dtype = torch.float64)
    x = torch.randn(shape, device = device)
    trajectories = [x]
    for i in range(num_sampling_steps):
      t, t_next = timesteps[i], timesteps[i + 1]
      dt = float(t_next - t) 
      c_i, A_i, b_i_ = (c, A, b) if i < num_sampling_steps - 1 else self.RK_TABLEAUS[1]
      ks = []
      for stage in range(len(c_i)):
        x_stage = x
        for j, a_ij in enumerate(A_i[stage]):
          if a_ij != 0.:
            x_stage = x_stage + dt * a_ij * ks[j]
        t_stage = torch.full((shape[0], ), float(t + c_i[stage] * dt), device = device, dtype = torch.float64)
        ks.append(self.vp_v_field(
          model,
          x_stage,
          t_stage,
          beta_min,
          beta_dist,
          condition,
          clipping,
          lower_clip,
          upper_clip,
        ))
      x = x + dt * sum(b_i * k_i for b_i, k_i in zip(b_i_, ks) if b_i != 0.)
      trajectories.append(x)

    if denoise_final:
      t0 = torch.full((shape[0], ), epsilon_t, device = device, dtype = torch.float64)
      alpha_0, sigma_0 = self.vp_alpha_sigma(t0, shape, beta_min, beta_dist)
      out = self.model_output(model, x, t0.float(), condition)
      _, x = self.predict_eps_x0(out, x, alpha_0, sigma_0, clipping, lower_clip, upper_clip)
      trajectories.append(x)
    return x, torch.stack(trajectories, dim = 0)