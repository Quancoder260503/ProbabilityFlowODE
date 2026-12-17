### VP Running
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from Toydata import *
from VPEGaussianDiffusion import * 
from PlotToy import *


class FlowMLP(nn.Module):
  def __init__(self, ffn_dim = 256, num_blocks = 4, num_fourier = 64, fourier_sigma = 3.0, time_dim = 32):
    super().__init__()
    self.register_buffer('B', torch.randn(2, num_fourier) * fourier_sigma)
    self.time_freqs = torch.exp(torch.linspace(0, math.log(1000), time_dim // 2))
    self.input_proj = nn.Linear(2 * num_fourier + time_dim, ffn_dim)
    self.blocks = nn.ModuleList([
      nn.Sequential(
        nn.LayerNorm(ffn_dim),
        nn.Linear(ffn_dim, ffn_dim),
        nn.SiLU(),
        nn.Linear(ffn_dim, ffn_dim),
      )
      for _ in range(num_blocks)
    ])
    self.output_proj = nn.Linear(ffn_dim, 2)

  def forward(self, x, t):
    z = 2 * math.pi * x @ self.B
    x_feat = torch.cat([torch.sin(z), torch.cos(z)], dim = -1)
    tt = t  * self.time_freqs.to(t.device)
    t_feat = torch.cat([torch.sin(tt), torch.cos(tt)], dim = -1)
    h = self.input_proj(torch.cat([x_feat, t_feat], dim = -1))
    for block in self.blocks:
      h = h + block(h)
    return self.output_proj(h)

data_fn = lambda num_samples : get_mixture_of_gaussian(num_samples, means = ((3, 3), (3, 0), (3, -3)), std = .5)
device = 'cuda'
eps_model = FlowMLP().to(device)
optimizer = torch.optim.AdamW(eps_model.parameters(), lr = 1e-3)
gaussian_diffusion = VPEGaussianDiffusion(noise_schedule = 'linear', num_diffusion_steps = 1000, obj = 'eps')
num_epochs = 20000
n_samples = 2000
n_features = 2
random_state = 42
cluster_std = 0.5
centers = 3
num_proj_vectors = 10

### Parameters for Variance Preserving Training 
BETA_MIN = 0.1
BETA_MAX = 20.
EPSILON_T = 1e-3

### Parameters for Variance Exploding Training 
SIGMA_MIN = 0.01 
SIGMA_MAX = 80. 

"""
================================
Training Variance Preserving
================================
"""

def train_vp(save_path):
  # ### Fisher information objective for score matching using Tweedie Formula
  for i in range(num_epochs):
    x_data = torch.tensor(data_fn(n_samples), dtype = torch.float32).to(device)
    #mean = x_data.mean(0)
    #std = x_data.std(0)
    #x_data = (x_data - mean) / (std + 1e-5)
    t = torch.rand(size = (x_data.shape[0],), device = x_data.device) + EPSILON_T
    x_t, noise = gaussian_diffusion.vp_sample(x_data, t, beta_dist = BETA_MAX - BETA_MIN, beta_min = BETA_MIN)  

    pred_noise = eps_model(x_t, t)
    loss = F.mse_loss(pred_noise, noise)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    if i % 100 == 0:
      print(f"step {i} | loss: {loss.item():.4f}")
    
  x_data = torch.tensor(data_fn(100000), dtype = torch.float32).to(device) 
  mean = x_data.mean(0) 
  std = x_data.std(0)
  torch.save({"model" : eps_model.state_dict(), "mu" : mean, "std" : std}, save_path)
  

def inference_vp(model_path, output_path):
  num_diffusion_steps = 10
  grid_n = 14
  fps = 30
  duration = 7
  num_samples = 2000

  ckpt = torch.load(model_path, weights_only = False)
  eps_model.load_state_dict(state_dict = ckpt['model'])
  eps_model.eval()
  mu, sd = ckpt['mu'].cpu().numpy(), ckpt['std'].cpu().numpy()

  def score_fn(x, t):
    """
    :param x : np.ndarray (M, 2), in standardized space
    :param t : int timestep in [0, 999]
    :return : np.ndarray (M, 2), the score = -eps / sigma_t
    """
    with torch.no_grad():
      t = max(t / 1000., EPSILON_T)
      x_tensor = torch.tensor(x, dtype = torch.float32, device = device)
      t_tensor = torch.full((len(x), ), t, dtype = torch.float32, device = device)
      out = eps_model(x_tensor, t_tensor).cpu().numpy()
      log_mean = -0.25 * t ** 2 * (BETA_MAX - BETA_MIN) - 0.5 * t * BETA_MIN
      std = math.sqrt(-math.expm1(2 * log_mean))
    return -out / std

  data = data_fn(num_samples)
  time_steps = np.linspace(gaussian_diffusion.num_timesteps - 1, 0, num_diffusion_steps + 1).round().astype(int)
  trajectories = gaussian_diffusion.vp_sampling(
    model = eps_model,
    shape = (num_samples, 2),
    beta_min = BETA_MIN,
    beta_dist = BETA_MAX - BETA_MIN,
    condition = None,
    num_sampling_steps = num_diffusion_steps,
    device = device,
    order = 2,
    epsilon_t = EPSILON_T,
    clipping = False,
    denoise_final = False,
  )[1].detach().cpu().numpy()

  visualizing_score_field_flow(
    trajectories,
    time_steps,
    score_fn,
    gaussian_diffusion,
    data,
    output = output_path,
    num_samples = num_samples,
    grid_n = grid_n,
    fps = fps,
    duration = duration,
  )

  samples = trajectories[-1] 
  return samples


"""
================================
Training Variance Exploding 
================================
"""

def train_ve(save_path):
  # ### Fisher information objective for score matching using Tweedie Formula
  for i in range(num_epochs):
    x_data = torch.tensor(data_fn(n_samples), dtype = torch.float32).to(device)
    #mean = x_data.mean(0)
    #std = x_data.std(0)
    #x_data = (x_data - mean) / (std + 1e-5)
    t = torch.rand(size = (x_data.shape[0],), device = x_data.device) + EPSILON_T
    x_t, noise = gaussian_diffusion.ve_sample(x_data, t, log_sigma_min = math.log(SIGMA_MIN), log_sigma_max = math.log(SIGMA_MAX))  
    pred_noise = eps_model(x_t, t * 1000.)
    loss = F.mse_loss(pred_noise, noise)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    if i % 100 == 0:
      print(f"step {i} | loss: {loss.item():.4f}")
    
  x_data = torch.tensor(data_fn(100000), dtype = torch.float32).to(device) 
  mean = x_data.mean(0) 
  std = x_data.std(0)
  torch.save({"model" : eps_model.state_dict(), "mu" : mean, "std" : std}, save_path)
  

def inference_ve(model_path, output_path):
  num_diffusion_steps = 100
  grid_n = 14
  fps = 30
  duration = 7
  num_samples = 2000

  ckpt = torch.load(model_path, weights_only = False)
  eps_model.load_state_dict(state_dict = ckpt['model'])
  eps_model.eval()
  mu, sd = ckpt['mu'].cpu().numpy(), ckpt['std'].cpu().numpy()

  def score_fn(x, t):
    """
    :param x : np.ndarray (M, 2), in standardized space
    :param t : int timestep in [0, 999]
    :return : np.ndarray (M, 2), the score = -eps / sigma_t
    """
    with torch.no_grad():
      t = max(t / 1000., EPSILON_T)
      x_tensor = torch.tensor(x, dtype = torch.float32, device = device)
      t_tensor = torch.full((len(x), ), t, dtype = torch.float32, device = device)
      out = eps_model(x_tensor, t_tensor * 1000.).cpu().numpy()
      std = torch.exp((1 - t_tensor) * math.log(SIGMA_MIN) + t_tensor * math.log(SIGMA_MAX)).unsqueeze(1).cpu().numpy()
    return -out / std

  data = data_fn(num_samples)
  time_steps = np.linspace(gaussian_diffusion.num_timesteps - 1, 0, num_diffusion_steps + 1).round().astype(int)
  trajectories = gaussian_diffusion.ve_sampling(
    model = eps_model,
    shape = (num_samples, 2),
    log_sigma_min = math.log(SIGMA_MIN), 
    log_sigma_max = math.log(SIGMA_MAX), 
    condition = None,
    num_sampling_steps = num_diffusion_steps,
    device = device,
    order = 2,
    epsilon_t = EPSILON_T,
    clipping = False,
    denoise_final = False,
  )[1].detach().cpu().numpy()

  visualizing_score_field_flow(
    trajectories,
    time_steps,
    score_fn,
    gaussian_diffusion,
    data,
    output = output_path,
    num_samples = num_samples,
    grid_n = grid_n,
    fps = fps,
    duration = duration,
  )
  samples = trajectories[-1] 
  return samples

"""
====================================
Training Euclidating Diffusion Model
====================================
EDM introduce tricks to scale the range for the output into an "easy to compute" range for neural network, 
that is for variance exploding case, we now that it's the case that the conditional distribution p_{t | 0} 
has pretty large variance, hence in order to alleviate this issue, EDM scale the noise back into an acceptable 
range or neural network to learn. 
"""

def train_edm(save_path):
  # we know that p(x_t | x_data) = N(x_t | x_0 * s(t), s(t) ^ 2 sigma(t) ^ 2 * I) = s(t) * N(x_t / s(t) | x_data; sigma(t) ^ 2 * I) 
  # we set \hat{x}_t = x_t / s(t) = x_data + \sigma(t) * eps -> c_skip(sigma) * hat(x_t) = c_skip(sigma) * (x_data + eps * sigma) # scale this 

  # D(x_data + sigma * eps, t(sigma)) = c_skip(sigma) * (x_data + eps * sigma) + c_out(sigma) * F(c_in(sigma) * (x_data + sigma * eps), c_noise(sigma)) 
  # c_in(sigma) = 1 / sqrt{sigma ^ 2 + sigma_data ^ 2}
  # c_out(sigma) = (sigma * sigma_data) / sqrt{sigma ^ 2 + sigma_data ^ 2} 
  # c_skip(sigma) = sigma_data ^ 2 / (sigma ^ 2 + sigma_data ^ 2) 
  # lambda(sigma) = (sigma ^ 2 + sigma_data ^ 2) / (sigma * sigma_data) ^ 2 
  # L = lambda(sigma) c_out(sigma) ** 2 || F_theta - 1 / c(out) * (x_data - c_skip(y + eps * sigma))||_2 ^ 2 
  # in fact, F_{theta} approximate 1 / c_out * (x_data * (1 - skip) - skip * sigma * eps))], which in other word is a mixture between real data 
  # and sigma, D_theta is still approximating pure data signal; 
  #  D_{theta}(x, sigma) = x_data + sigma * eps => D_theta(x, sigma) = x_data + sigma * -nabla 
  #  
  # dx / dt = [f(x, t) - g(t) ^ 2 \nabla_x \log p_t(x)] 
  #         = [f(x, t) - g(t) ^ 2 \nabla_x log N(x / s(t); x sigma ^ 2 * I)] 
  #         = [f(\hat{x} s(t), t) - g(t) ^ 2  * \nabla_{\hat{x} s(t)} log N(x / s(t); sigma ^ 2 I)]
  #         = [f(\hat{x} s(t), t) - g(t) ^ 2  / s(t) * \nabla_{\hat{x}} log(\hat{x}; sigma ^ 2 I)] 
  #         = [f(\hat{x} s(t), t) - g(t) ^ 2 / s(t) * (D(\hat{x}, sigma) - \hat{x}) / sigma ** 2] 
  #  From this, we can re-arranging this to give a better parameterization. 

  for i in range(num_epochs): 
    x_data = torch.tensor(data_fn(n_samples), dtype = torch.float32).to(device)
    sigma_data = x_data.std(0, keepdim = True)   

    eps = torch.randn_like(x_data)
    sigma = torch.exp(-1.2 + 1.2 * torch.randn(x_data.shape[0], 1, device = device))
    c_in = 1 / torch.sqrt(sigma_data ** 2 + sigma ** 2) 
    c_out = (sigma_data * sigma) / torch.sqrt(sigma_data ** 2 + sigma ** 2)
    c_skip = sigma_data ** 2 / (sigma_data ** 2 + sigma ** 2) 
    c_noise = 0.25 * torch.log(sigma) 
    lamb = (sigma_data ** 2 + sigma ** 2) / (sigma * sigma_data) ** 2 

    out = eps_model(c_in * (x_data + sigma * eps), c_noise)
  

    obj = lamb * (c_out * out - (x_data - c_skip * (x_data + eps * sigma))) ** 2
    obj = obj.mean()

    obj.backward()
    optimizer.step()
    optimizer.zero_grad()

    if i % 100 == 0:
      print(f"step {i} | loss: {obj.item():.4f}")
    
  x_data = torch.tensor(data_fn(100000), dtype = torch.float32).to(device) 
  mean = x_data.mean(0) 
  std = x_data.std(0)
  torch.save({"model" : eps_model.state_dict(), "mu" : mean, "std" : std}, save_path)



def inference_edm(model_path, output_path, order, num_sampling_steps, use_fast_solver = True):
  grid_n = 14
  fps = 1
  duration = 7
  num_samples = 2000

  ckpt = torch.load(model_path, weights_only = False)
  eps_model.load_state_dict(state_dict = ckpt['model'])
  eps_model.eval()
  mu, sd = ckpt['mu'].cpu().numpy(), ckpt['std'].cpu().numpy()


  data = data_fn(num_samples)
  
  rho = 7
  ramp = np.linspace(0, 1, num_sampling_steps + 1)
  sigmas = (SIGMA_MAX ** (1 / rho) + ramp * (SIGMA_MIN ** (1 / rho) - SIGMA_MAX ** (1 / rho))) ** rho
  gaussian_diffusion.sigma_data = torch.tensor(sd)
  trajectories = gaussian_diffusion.fast_variance_sampler(
    model = eps_model,
    shape = (num_samples, 2), 
    num_diffusion_steps = num_sampling_steps,
    device = 'cuda', 
    radian_space = True,
    discretization = 'edm', 
    solver_order = order, 
    sigma_min = SIGMA_MIN, 
    sigma_max = SIGMA_MAX, 
    condition = None,
    epsilon_s = EPSILON_T,
    rho = 7, 
  )[1].detach().cpu().numpy()

  animate_toy_trajectories(trajectories, sigmas, data, output_path, fps = fps, duration = duration)

# train_vp(f'toy_data_vp_beta_min_{BETA_MIN}_beta_max_{BETA_MAX}.ckpt')
# inference_vp(
#  model_path = f'toy_data_vp_beta_min_{BETA_MIN}_beta_max_{BETA_MAX}.ckpt', 
#  output_path = f'toy_data_vp_beta_min_{BETA_MIN}_beta_max_{BETA_MAX}.gif', 
# )
#train_edm(f'ckpt/toy_data_edm.ckpt')
ORDER = 4
NUM_SAMPLING_STEPS = 2
FAST_SOLVER = True
inference_edm(
  num_sampling_steps = NUM_SAMPLING_STEPS, 
  model_path = f'ckpt/toy_data_edm.ckpt', 
  output_path = f'gif/toy_data_fast_edm_{ORDER}_steps_{NUM_SAMPLING_STEPS}_fast_solver_{FAST_SOLVER}.gif',
  order = ORDER, 
  use_fast_solver = FAST_SOLVER, 
)
