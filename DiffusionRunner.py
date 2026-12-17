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
from torchvision.utils import make_grid
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
from einops import reduce # used in train_one_epoch / eval_one_epoch
from Unet import Unet
from EMA import EMAHelper
from VPEGaussianDiffusion import VPEGaussianDiffusion
from torch.utils.data import DataLoader
import shutil
import torch_fidelity
from Dataset import *
sns.set_style("darkgrid")


def to_float(value):
  """
  Convert a logged value to a python float.
  :param value : a python number or a 0-d tensor (possibly on the GPU)
  :return : the value as a python float, so that it can be logged or written to CSV
  """
  return value.item() if torch.is_tensor(value) else float(value)


class AverageMeter(object):
  """
  Running average of a scalar (e.g. the loss over an epoch).
  """
  def __init__(self):
    """
    Running average, starts empty.
    :return : None
    """
    self.reset()

  def reset(self):
    """
    Forget every value seen so far.
    :return : None
    """
    self.sum = 0.0
    self.count = 0
    self.avg = 0.0

  def update(self, value, n = 1):
    """
    Add a value to the running average.
    :param value : a python number or a 0-d tensor
    :param n : how many samples value is the average of (its weight)
    :return : None
    """
    self.sum += to_float(value) * n
    self.count += n
    self.avg = self.sum / self.count


class Runner(ABC):
  """
  Base runner : model, optimiser, learning rate schedule, EMA, diffusion, training loop and checkpoints.
  A subclass provides the data : init_data() (train / val generators) and prepare_batch().
  """
  def __init__(self, params, logger, tblogger):
    """
    Builds the data loaders, model, optimiser, learning rate schedule, EMA copy and diffusion, then resumes if asked.
    :param params : dict of settings, see args.py (get_params(args))
    :param logger : python logger for text logs
    :param tblogger : torch.utils.tensorboard SummaryWriter for scalars
    :return : None
    """
    self._params = params
    self._device = self._params["device"]
    self._logger = logger
    self._tblogger = tblogger
    thisname = self.__class__.__name__

    self.init_data()
    self.init_model()
    self._model.to(self._device)
    self._optimizer_fn = self.select_optimizer()
    self._params.setdefault("learning_rate_type", "epochwise") # 'stepwise' or 'epochwise'
    self.select_lr_fn()
    self.ema_helper_init()
    self.init_algo()
    self.inverse_data_transform = transforms.Compose([
      transforms.Lambda(lambda x : ((x + 1.0) / 2.0).clamp(0.0, 1.0)), # [-1, 1] -> [0, 1]
      transforms.ToPILImage(),
    ])

    nparams = sum(p.numel() for p in self._model.parameters() if p.requires_grad)
    self._logger.info(f"[INFO] ({thisname}) This module has {nparams} parameters!")
    self._logger.info(f"[INFO] ({thisname}) Initializing ModelFn with params")

    self._global_step = 1
    self._epoch = -1
    self.train_losses = AverageMeter()
    self.val_losses = AverageMeter()
    self.finetune_init()

  '''
  ===============================================
    Preparing dataset 
  ===============================================
  '''
  
  def init_data(self):
    """
    Creates self.train_generator and self.val_generator from params['dataset'].
    :return : None
    """
    train_dataset, val_dataset, num_channels = get_dataset(
      dataset_name = self._params["dataset"],
      path = self._params["path"],
      image_size = self._params["image_size"],
      random_flip = self._params["random_flip"],
      download = self._params["download"],
      lsun_category = self._params["lsun_category"],
    )
    assert self._params["in_channels"] == num_channels, f"{self._params['dataset']} has {num_channels} channel(s), but in_channels is {self._params['in_channels']}"

    pin_memory = str(self._params["device"]).startswith("cuda")
    self.train_generator = DataLoader(
      dataset = train_dataset,
      batch_size = self._params["batch_size"],
      shuffle = True,
      drop_last = True, # every batch has batch_size images
      pin_memory = pin_memory,
      num_workers = self._params["num_workers"],
    )

    self.val_generator = DataLoader(
      dataset = val_dataset,
      batch_size = self._params["batch_size"],
      shuffle = False,
      pin_memory = pin_memory,
      num_workers = self._params["num_workers"],
    )


  '''
  ===============================================
    Initialize model, optimizer, EMA, diffusion 
  ===============================================
  '''
  
  def init_model(self):
    """
    Creates self._model (the Unet) from params.
    :return : None
    """
    if self._params["model_architecture"] == "unet":
      self._model = Unet(
        image_size = self._params["image_size"],
        in_channels = self._params["in_channels"],
        model_channels = self._params["model_channels"],
        out_channels = self._params["out_channels"],
        num_residual_blocks = self._params["num_residual_blocks"],
        attention_resolutions = self._params["attention_resolutions"],
        diffusion_num_time_steps = self._params["diffusion_num_timesteps"],
        dropout = self._params["dropout"],
        channel_mult = self._params["channel_mult"],
        conv_resample = self._params["conv_resample"],
        dims = self._params["dims"],
        num_classes = self._params["num_classes"],
        num_attention_heads = self._params["num_attention_heads"],
        use_scale_shift_norm = self._params["use_scale_shift_norm"],
        residual_block_up_down = self._params["residual_block_up_down"],
        embedding_to_model_dim_ratio = self._params["embedding_to_model_dim_ratio"],
      )
    else:
      raise NotImplementedError(f"Model architecture {self._params['model_architecture']} not found")

  def select_optimizer(self):
    """
    Optimiser named by params['optimizer'], with params['learning_rate'] and params['weight_decay'].
    :return : a torch optimiser over all model parameters
    """
    weight_decay = self._params.get("weight_decay", 0.0)
    if self._params["optimizer"] == "AdamW":
      return torch.optim.AdamW(params = self._model.parameters(), lr = self._params["learning_rate"], betas = tuple(self._params["betas"]), weight_decay = weight_decay)
    elif self._params["optimizer"] == "Adam":
      return torch.optim.Adam(params = self._model.parameters(), lr = self._params["learning_rate"], betas = tuple(self._params["betas"]), weight_decay = weight_decay)
    elif self._params["optimizer"] == "RMSProp":
      return torch.optim.RMSprop(params = self._model.parameters(), lr = self._params["learning_rate"], weight_decay = weight_decay)
    elif self._params["optimizer"] == "SGD":
      return torch.optim.SGD(params = self._model.parameters(), lr = self._params["learning_rate"], weight_decay = weight_decay)
    raise NotImplementedError(f"Optimizer {self._params['optimizer']} not supported")

  def select_lr_fn(self):
    """
    Calls the selection of learning rate function and stores it in self._lr_scheduler.
    :return : None
    """
    self._lr_scheduler = self.get_lr_fn()

  def get_lr_fn(self):
    """
    Learning rate scheduler named by params['learning_rate_fn'].
    :return : a torch learning rate scheduler
    """
    if self._params["learning_rate_fn"] == "step":
      return torch.optim.lr_scheduler.StepLR(self._optimizer_fn, step_size = self._params["lr_step_size"], gamma = self._params["step_gamma"])
    elif self._params["learning_rate_fn"] == "exponential":
      return torch.optim.lr_scheduler.ExponentialLR(self._optimizer_fn, gamma = self._params["exp_gamma"])
    elif self._params["learning_rate_fn"] == "linear":
      ## lr factor goes linearly from 1.0 to 0.5 over max_epochs
      T = self._params["max_epochs"]
      m = (0.5 - 1.0) / T
      return torch.optim.lr_scheduler.LambdaLR(self._optimizer_fn, lr_lambda = lambda epoch : m * epoch + 1.0)
    elif self._params["learning_rate_fn"] == "decay":
      return torch.optim.lr_scheduler.LinearLR(
        optimizer = self._optimizer_fn,
        total_iters = self._params["max_epochs"],
        start_factor = 1.0,
        end_factor = self._params["end_learning_rate"] / self._params["learning_rate"],
      )
    elif self._params["learning_rate_fn"] == "milestones":
      return torch.optim.lr_scheduler.MultiStepLR(optimizer = self._optimizer_fn, milestones = self._params["milestones"], gamma = self._params["milestone_gamma"])
    raise ValueError(f"Unknown learning rate function: {self._params['learning_rate_fn']}")

  def update_learning_rate(self, epoch_step, mode = "stepwise"):
    """
    Step the scheduler only when the mode matches params['learning_rate_type'].
    :param epoch_step : the epoch (or step) index, used for logging
    :param mode : 'stepwise' or 'epochwise'
    :return : None
    """
    if self._params["learning_rate_type"] == mode:
      self._lr_scheduler.step()
      self._params["learning_rate"] = self._lr_scheduler.get_last_lr()[0]
      self._tblogger.add_scalar("learning_rate/lr", self._params["learning_rate"], epoch_step) # log the new value

  def ema_helper_init(self):
    """
    Creates the EMA helper and a frozen copy of the model that holds the averaged weights.
    :return : None
    """
    self._ema_helper = EMAHelper(mu = self._params["ema_rate"])
    self._ema_model = copy.deepcopy(self._model).eval().requires_grad_(False)

  def init_algo(self):
    """
    Creates the diffusion process. sigma_data and c_noise_scale are set from params, so the samplers 
    (variance_sampler, fast_variance_sampler) use the same preconditioning as edm_loss.
    :return : None
    """
    obj = self._params.get("obj", "eps")
    self.vpe_gaussian_diffusion = VPEGaussianDiffusion(
      noise_schedule = self._params["noise_scheduler"],
      num_diffusion_steps = self._params["diffusion_num_timesteps"],
      cfg_scale = self._params.get("cfg_scale", 1.0),
      obj = obj if obj in ("eps", "score_fn", "x_data") else "eps", # EDM ignores obj, the network output is F_theta
      clipped_denoiser = self._params.get("clipped_denoiser", True),
    )
    self.vpe_gaussian_diffusion.sigma_data = torch.tensor([[self._params.get("sigma_data", 0.5)]], dtype = torch.float32)
    self.vpe_gaussian_diffusion.c_noise_scale = self._params.get("c_noise_scale", 1000.)

  def sampling_timesteps(self, batch_size: int) -> torch.Tensor:
    """
    Discrete timesteps for DDPM-style training (not used by the EDM loss).
    :param batch_size : number of timesteps to draw
    :return : long tensor of shape (batch_size,) with timesteps in {0, ..., T - 1}
    """
    T = self._params["diffusion_num_timesteps"]
    time_sampling = self._params["timesteps_sampling"]

    if time_sampling == "antithetic_sampling":
      ## half the batch gets t, the other half T - 1 - t, so each batch covers both ends of the schedule
      timesteps = torch.randint(low = 0, high = T, size = (batch_size // 2 + 1,))
      timesteps = torch.cat([timesteps, T - 1 - timesteps], dim = 0)[: batch_size]
    elif time_sampling == "uniform_time_sampling":
      timesteps = torch.randint(low = 0, high = T, size = (batch_size,))
    else:
      raise ValueError(f"Unknown timesteps_sampling: {time_sampling}")
    return timesteps.to(self._device)

  '''
  ===============================================
    Load and save checkpoints 
  ===============================================
  '''
  def checkpoint_path(self):
    """
    Where the checkpoint is saved and loaded.
    :return : <model_prefix>/models/model_ckpt.pth.tar
    """
    return os.path.join(self._params["model_prefix"], "models", "model_ckpt.pth.tar")

  def save_checkpoint(self, epoch):
    """
    Save model, optimiser, scheduler and EMA weights.
    :param epoch : the epoch just finished, stored so training can resume after it
    :return : None
    """
    model_path = self.checkpoint_path()
    os.makedirs(os.path.dirname(model_path), exist_ok = True)
    state = {
      "global_steps" : self._global_step,
      "epoch" : epoch,
      "model" : self._model.module.state_dict() if hasattr(self._model, "module") else self._model.state_dict(),
      "optimizer" : self._optimizer_fn.state_dict(),
      "lr_scheduler" : self._lr_scheduler.state_dict(),
      "ema_model" : self._ema_model.state_dict(),
    }
    torch.save(state, model_path)

  def finetune_init(self):
    """
    Resume from the checkpoint when params['resume_training'] is set.
    :return : None
    """
    if not self._params.get("resume_training", False):
      return
    state = torch.load(self.checkpoint_path(), map_location = self._device)
    (self._model.module if hasattr(self._model, "module") else self._model).load_state_dict(state["model"])
    self._optimizer_fn.load_state_dict(state["optimizer"])
    self._lr_scheduler.load_state_dict(state["lr_scheduler"])
    self._ema_model.load_state_dict(state["ema_model"])
    self._global_step = state["global_steps"]
    self._epoch = state["epoch"]
    self._ema_helper.step = self._global_step # keep the EMA warm-up counter in sync
    self._params["learning_rate"] = self._lr_scheduler.get_last_lr()[0]
    self._logger.info(f"[INFO] Resumed from {self.checkpoint_path()} at epoch {self._epoch}, step {self._global_step}")


  '''
  ===============================================
    Training 
  ===============================================
  '''

  def edm_loss(self, x_data):
    """
    EDM objective (Karras et al 2022), sigma_data = params['sigma_data'] (0.5 by default)
      ln(sigma) ~ N(P_mean, P_std^2), x = x_0 + sigma * eps
      D(x; sigma) = c_skip * x + c_out * F(c_in * x, c_noise)
      loss = lambda(sigma) * || D(x; sigma) - x_0 ||^2, lambda = 1 / c_out^2
    :param x_data : clean images in [-1, 1], tensor of shape (B, C, H, W) on self._device
    :return : the loss averaged over the batch, a scalar tensor
    """
    sigma_data = self._params.get("sigma_data", 0.5)
    batch_size = x_data.shape[0]
    eps = torch.randn_like(x_data)
    log_sigma = self._params.get("P_mean", -1.2) + self._params.get("P_std", 1.2) * torch.randn(batch_size, device = x_data.device)
    sigma = log_sigma.exp().view(
      batch_size, 
      *([1] * (x_data.dim() - 1))
    ) # (B, 1, 1, 1), broadcasts over the image
    c_in = 1 / torch.sqrt(sigma_data ** 2 + sigma ** 2)
    c_out = (sigma_data * sigma) / torch.sqrt(sigma_data ** 2 + sigma ** 2)
    c_skip = sigma_data ** 2 / (sigma_data ** 2 + sigma ** 2)
    c_noise = 0.25 * torch.log(sigma)
    lamb = (sigma_data ** 2 + sigma ** 2) / (sigma * sigma_data) ** 2

    x_noisy = x_data + sigma * eps
    out = self._model(
      c_in * x_noisy, 
      c_noise.flatten() * self._params.get("c_noise_scale", 1000.), # (B,), same scaling as VPEGaussianDiffusion.get_edm_out
    )
    obj = lamb * (c_skip * x_noisy + c_out * out - x_data) ** 2
    return reduce(obj, "b ... -> b", "mean").mean()

  def train_one_epoch(self):
    """
    One pass over the training set : EDM loss, gradient clipping (params['max_grad']), optimiser step, EMA update.
    :return : None
    """
    for index, (x_data, _) in enumerate(self.train_generator):
      x_data = x_data.to(self._device).float()
      self._optimizer_fn.zero_grad()
      loss = self.edm_loss(x_data)
      loss.backward() 
      if self._params.get("max_grad") is not None and self._params["max_grad"] > 0: 
        torch.nn.utils.clip_grad_norm_(
          self._model.parameters(), 
          max_norm = self._params["max_grad"],
        )

      self._optimizer_fn.step() # update the weights 
      self.update_learning_rate(self._global_step, mode = 'stepwise') # change the learning rate in case we getting closer to the local optima
      self.train_losses.update(loss.item())
      self._tblogger.add_scalar('Loss/train', loss.item(), self._global_step)
      self._ema_helper.update_ema(self._ema_model, self._model, step_start_ema = self._params['step_start_ema']) # store EMA weights for higher-quality sampling 
      self._global_step += 1
      # Logging 
      if index % 100 == 0:
        self._logger.info(f"Train objective stats : epoch {self.curr_epoch} | step {index} | avg_loss : {self.train_losses.avg} | learning_rate : {self._params['learning_rate']}")
      del loss, x_data

    self._tblogger.add_scalar('Loss/train_epoch', self.train_losses.avg, self.curr_epoch)
    self._logger.info('>>> Epoch: {} | Time: {:.2f} | Train Loss: {} | Learning Rate : {:.5f}'.format(
      self.curr_epoch, 
      time.time() - self.start_time, 
      self.train_losses.avg, 
      self._lr_scheduler.get_last_lr()[0])
    )

  @torch.no_grad()
  def eval_one_epoch(self):
    """
    One pass over the validation set with the EDM loss, no gradients.
    :return : None
    """
    for index, (x_data, _) in enumerate(self.val_generator):
      x_data = x_data.to(self._device).float()
      loss = self.edm_loss(x_data)
      self.val_losses.update(loss.item(), n = x_data.shape[0])
      del loss, x_data

    self._tblogger.add_scalar('Loss/val', self.val_losses.avg, self.curr_epoch)
    self._logger.info('>>> Epoch: {} | Time: {:.2f} | Val Loss: {}'.format(
        self.curr_epoch, time.time() - self.start_time, self.val_losses.avg))


  def train(self):
    """
    Main training loop : train, evaluate and update the learning rate every epoch, saving checkpoints
    every snapshot_saving_steps epochs and computing FID / KID / IS every save_metrics epochs.
    :return : None
    """
    self._params["learning_rate"] = self._lr_scheduler.get_last_lr()[0]
    thisname = self.__class__.__name__
    self._logger.info("=" * 90)
    self._logger.info(f"[INFO] {thisname} | global step : {self._global_step:06d} | epoch : {(self._epoch + 1):06d} | Start training")
    self._logger.info("=" * 90)

    e = self._epoch # so the final save works even if no epoch is left to run
    for e in range(self._epoch + 1, self._params["max_epochs"]):
      self._scalars = {}
      self.curr_epoch = e
      self.start_time = time.time()
      self.train_losses.reset()
      self.val_losses.reset()

      self._model.train()
      self.train_one_epoch()
      self._model.eval()
      self.eval_one_epoch()
      self.update_learning_rate(e, mode = "epochwise")
      if (e + 1) % self._params["snapshot_saving_steps"] == 0:
        self.save_checkpoint(e)
      if (e + 1) % self._params['save_metrics'] == 0: 
        self.compute_metrics(e) 

    # save the last one
    self.save_checkpoint(e)

  '''
  ===============================================
    Sampling for display and evaluation
  ===============================================
  '''

  def sampler_kwargs(self):
    """
    Sampler settings from params (see args.py), so every call site samples the same way.
    :return : dict of keyword arguments for sampling_fn
    """
    return dict(
      sampler = self._params.get("sampler", "edm"),
      num_sampling_steps = self._params.get("num_sampling_steps", 18),
      sigma_min = self._params.get("sigma_min", None),
      sigma_max = self._params.get("sigma_max", None),
      solver_order = self._params.get("solver_order", 2),
      radian_space = self._params.get("radian_space", False),
      discretization = self._params.get("discretization", "edm"),
      schedule = self._params.get("schedule", "linear"),
      scaling = self._params.get("scaling", "none"),
      epsilon_s = self._params.get("epsilon_s", 1e-3),
      rho = self._params.get("rho", 7.),
      S_churn = self._params.get("S_churn", 0.),
      S_min = self._params.get("S_min", 0.),
      S_max = self._params.get("S_max", float("inf")),
      S_noise = self._params.get("S_noise", 1.),
    )

  def sampling_fn(
    self, 
    model, 
    shape, 
    device,
    sampler = "edm", 
    num_sampling_steps = 18, 
    sigma_min = None,
    sigma_max = None, 
    solver_order = 2, 
    radian_space = False, 
    discretization = "edm", 
    schedule = "linear", 
    scaling = "none", 
    epsilon_s = 1e-3, 
    rho = 7., 
    S_churn = 0., 
    S_min = 0., 
    S_max = float("inf"), 
    S_noise = 1., 
    condition = None, 
    traj = True
  ): 
    """
    Generate images with one of the EDM samplers.
    :param model : the network (usually self.sampling_model(), the EMA weights)
    :param shape : (B, C, H, W) of the samples
    :param device : where to sample
    :param sampler : 
        'edm'            : variance_sampler, deterministic Euler (solver_order 1) or Heun (2) on the probability flow ODE, 
                           with the vp / ve / edm discretization, schedule and scaling of Table 1 in Karras et al 2022
        'fast_edm'       : fast_variance_sampler, Runge-Kutta of order 1 to 4 in omega = arctan(sigma / sigma_data) space
        'edm_stochastic' : Algorithm 2 of Karras et al 2022 (S_churn > 0 adds noise back at every step), Euler or Heun
    :param num_sampling_steps : number of noise levels N (network calls : N for Euler, about 2N for Heun)
    :param sigma_min : smallest noise level, None = 0.002
    :param sigma_max : largest noise level, None = 80
    :param solver_order : 1 or 2 for 'edm' and 'edm_stochastic', 1 to 4 for 'fast_edm'
    :param radian_space : 'fast_edm' only, space the noise levels uniformly in omega instead of with the discretization
    :param discretization : 'edm', 'vp' or 've', how the noise levels are spaced ('edm' and 'fast_edm')
    :param schedule : sigma(t), 'linear', 'vp' or 've' ('edm' and 'fast_edm')
    :param scaling : s(t), 'none' or 'vp' ('edm' and 'fast_edm')
    :param epsilon_s : smallest t of the vp discretization
    :param rho : exponent of the edm discretization
    :param S_churn : 'edm_stochastic' only, total amount of noise added back (0 = deterministic)
    :param S_min : 'edm_stochastic' only, churn is applied for sigma in [S_min, S_max]
    :param S_max : 'edm_stochastic' only, see S_min
    :param S_noise : 'edm_stochastic' only, std multiplier of the added noise
    :param condition : optional condition passed to the network
    :param traj : whether to return the trajectory as well
    :return : if traj, (x_0 of shape `shape`, trajectories of shape [N + 1, *shape] from noise to data, 
               predicted x_0 at every step of shape [N, *shape] or None when the sampler does not keep it), else x_0 only
    """
    sigma_min = sigma_min if sigma_min is not None else 0.002
    sigma_max = sigma_max if sigma_max is not None else 80.
    pred_x0 = None
    if sampler == "fast_edm": 
      x, trajectories = self.vpe_gaussian_diffusion.fast_variance_sampler(
        model = model, 
        shape = shape, 
        num_diffusion_steps = num_sampling_steps, 
        device = device, 
        solver_order = solver_order, 
        radian_space = radian_space, 
        discretization = discretization, 
        schedule = schedule, 
        scaling = scaling, 
        sigma_min = sigma_min, 
        sigma_max = sigma_max, 
        epsilon_s = epsilon_s, 
        rho = rho, 
        condition = condition, 
      )
    elif sampler == "edm": 
      assert solver_order in [1, 2], "variance_sampler supports solver_order 1 (Euler) or 2 (Heun), use sampler 'fast_edm' for 3 and 4"
      x, trajectories = self.vpe_gaussian_diffusion.variance_sampler(
        model = model, 
        shape = shape, 
        num_diffusion_steps = num_sampling_steps, 
        device = device, 
        solver_order = solver_order, 
        discretization = discretization, 
        schedule = schedule, 
        scaling = scaling, 
        sigma_min = sigma_min, 
        sigma_max = sigma_max,
        epsilon_s = epsilon_s, 
        rho = rho, 
        condition = condition
      )
    elif sampler == "edm_stochastic": 
      x, trajectories, pred_x0 = self.edm_stochastic_sampler(
        model = model, 
        shape = shape, 
        device = device, 
        num_sampling_steps = num_sampling_steps, 
        solver_order = solver_order, 
        sigma_min = sigma_min, 
        sigma_max = sigma_max, 
        rho = rho, 
        S_churn = S_churn, 
        S_min = S_min, 
        S_max = S_max, 
        S_noise = S_noise, 
        condition = condition, 
      )
    else : 
      raise NotImplementedError(f"Unknown sampler {sampler}, use 'edm', 'fast_edm' or 'edm_stochastic'")
    return (x, trajectories, pred_x0) if traj else x

  def edm_sigma_steps(self, num_sampling_steps, sigma_min, sigma_max, rho, device): 
    """
    Noise levels of the EDM discretization,
    sigma_i = (sigma_max^(1/rho) + i / (N - 1) * (sigma_min^(1/rho) - sigma_max^(1/rho)))^rho, then sigma_N = 0
    :param num_sampling_steps : N
    :param sigma_min : sigma_{N - 1}
    :param sigma_max : sigma_0
    :param rho : exponent, larger values spend more steps at low noise
    :param device : device of the returned tensor
    :return : float64 tensor of shape (N + 1,), decreasing from sigma_max to 0
    """
    step_indices = torch.arange(num_sampling_steps, dtype = torch.float64, device = device)
    sigma_steps = (sigma_max ** (1 / rho) + step_indices / max(num_sampling_steps - 1, 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([sigma_steps, torch.zeros_like(sigma_steps[:1])])

  @torch.no_grad()
  def edm_stochastic_sampler(
    self, 
    model, 
    shape, 
    device, 
    num_sampling_steps = 18, 
    solver_order = 2, 
    sigma_min = 0.002, 
    sigma_max = 80., 
    rho = 7., 
    S_churn = 0., 
    S_min = 0., 
    S_max = float("inf"), 
    S_noise = 1., 
    condition = None, 
    x_known = None, 
    mask = None, 
    resample_steps = 1, 
  ): 
    """
    Algorithm 2 of Karras et al 2022. With S_churn = 0 it is the deterministic Euler / Heun sampler.
    Inpainting : if x_known and mask are given, the known pixels are replaced by x_known + sigma * eps after every step, 
    and each step is redone resample_steps times (RePaint style) so the two regions agree.
    :param model : the network
    :param shape : (B, C, H, W) of the samples
    :param device : where to sample
    :param num_sampling_steps : number of noise levels N
    :param solver_order : 1 (Euler) or 2 (Heun)
    :param sigma_min : smallest non-zero noise level
    :param sigma_max : largest noise level
    :param rho : exponent of the edm discretization
    :param S_churn : total amount of noise added back (0 = deterministic)
    :param S_min : churn is applied for sigma in [S_min, S_max]
    :param S_max : see S_min
    :param S_noise : std multiplier of the added noise
    :param condition : optional condition passed to the network
    :param x_known : inpainting only, images whose known pixels are kept, shape `shape`
    :param mask : inpainting only, 1 = known pixel, 0 = pixel to generate, shape (B, 1, H, W)
    :param resample_steps : inpainting only, how many times each step is redone
    :return : (x_0 of shape `shape`, trajectories [N + 1, *shape] on the cpu, predicted x_0 [N, *shape] on the cpu)
    """
    assert solver_order in [1, 2], "edm_stochastic_sampler supports solver_order 1 (Euler) or 2 (Heun)"
    denoise = lambda x, sigma : self.vpe_gaussian_diffusion.get_edm_out(model, x, sigma, condition)[0]
    sigma_steps = self.edm_sigma_steps(num_sampling_steps, sigma_min, sigma_max, rho, device)
    inpainting = x_known is not None and mask is not None

    x_next = torch.randn(shape, device = device) * float(sigma_steps[0])
    if inpainting: 
      x_next = mask * (x_known + float(sigma_steps[0]) * torch.randn_like(x_known)) + (1 - mask) * x_next
    trajectories = [x_next.cpu()]
    pred_x0 = []
    for i in range(num_sampling_steps): 
      sigma_curr, sigma_next = float(sigma_steps[i]), float(sigma_steps[i + 1])
      for r in range(resample_steps if inpainting else 1): 
        x_curr = x_next
        # increase the noise level a little (churn) 
        gamma = min(S_churn / num_sampling_steps, math.sqrt(2) - 1) if S_min <= sigma_curr <= S_max else 0.
        sigma_hat = sigma_curr * (1 + gamma)
        x_hat = x_curr + math.sqrt(max(sigma_hat ** 2 - sigma_curr ** 2, 0.)) * S_noise * torch.randn_like(x_curr)

        # Euler step 
        denoised = denoise(x_hat, sigma_hat)
        d_curr = (x_hat - denoised) / sigma_hat
        x_next = x_hat + (sigma_next - sigma_hat) * d_curr

        # Heun correction, skipped on the last step to sigma = 0
        if solver_order == 2 and sigma_next > 0: 
          d_prime = (x_next - denoise(x_next, sigma_next)) / sigma_next
          x_next = x_hat + (sigma_next - sigma_hat) * (0.5 * d_curr + 0.5 * d_prime)

        if inpainting: 
          x_next = mask * (x_known + sigma_next * torch.randn_like(x_known)) + (1 - mask) * x_next
          if r + 1 < resample_steps and sigma_next > 0: # go back to sigma_curr and redo the step 
            x_next = x_next + math.sqrt(sigma_curr ** 2 - sigma_next ** 2) * torch.randn_like(x_next)
      trajectories.append(x_next.cpu())
      pred_x0.append(denoised.cpu())
    return x_next, torch.stack(trajectories, dim = 0), torch.stack(pred_x0, dim = 0)

  def sampling_model(self):
    """
    The EMA model (it already holds the averaged weights), in eval mode.
    :return : the EMA copy of the network
    """
    return self._ema_model.eval()

  def sample_shape(self, batch_size):
    """
    Shape of a batch of generated images.
    :param batch_size : number of images
    :return : (batch_size, in_channels, image_size, image_size)
    """
    return (batch_size, self._params["in_channels"], self._params["image_size"], self._params["image_size"])

  def frame_indices(self, num_frames_total): 
    """
    About num_gif_frames evenly spaced indices into a trajectory, always keeping the last frame.
    :param num_frames_total : length of the trajectory
    :return : list of frame indices
    """
    stride = max(1, num_frames_total // self._params["num_gif_frames"])
    indices = list(range(0, num_frames_total, stride))
    if indices[-1] != num_frames_total - 1: 
      indices.append(num_frames_total - 1)
    return indices

  def sample_fid(self):
    """
    Generate num_fid_samples images with the EMA weights and save each one as a png in <image_folder>/fid,
    for FID / KID / IS. No trajectory is kept, so this is the fast path for large numbers of images.
    :return : None
    """
    folder = os.path.join(self._params["image_folder"], "fid")
    os.makedirs(folder, exist_ok = True)
    model = self.sampling_model()
    num_images = self._params["num_fid_samples"]

    img_id = 0
    num_rounds = math.ceil(num_images / self._params["sampling_batch_size"])
    with torch.no_grad():
      for _ in tqdm.tqdm(range(num_rounds), desc = "Generating images for FID evaluation"):
        batch_size = min(self._params["sampling_batch_size"], num_images - img_id)
        samples = self.sampling_fn(
          model = model, 
          shape = self.sample_shape(batch_size), 
          device = self._device,
          traj = False, 
          **self.sampler_kwargs(), 
        )
        for image in samples.clamp(-1., 1.).cpu():
          np_img = np.array(self.inverse_data_transform(image))
          if np_img.ndim == 3 and np_img.shape[2] == 3:
            np_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR) # cv2 expects BGR
          cv2.imwrite(os.path.join(folder, f"{img_id}.png"), np_img)
          img_id += 1

  def compute_metrics(self, epoch : int):
    """
    Generate num_fid_samples images, then compute FID / KID / IS against the reference set.
    Reference: either a folder of real pngs (params["fid_reference_folder"]) or a torch-fidelity
    registered dataset name such as 'cifar10-train' (params["fid_reference_dataset"]).
    :param epoch : the epoch the metrics belong to, for logging and metrics.csv
    :return : dict with epoch, fid, kid_mean, kid_std, is_mean, is_std
    """

    folder = os.path.join(self._params["image_folder"], "fid")
    shutil.rmtree(folder, ignore_errors = True)       # no stale images from earlier runs
    torch.manual_seed(self._params.get("fid_seed", 0))
    self.sample_fid()

    reference = self._params.get("fid_reference_folder") or self._params.get("fid_reference_dataset", "cifar10-train")
    num_images = self._params["num_fid_samples"]

    metrics = torch_fidelity.calculate_metrics(
      input1 = folder,
      input2 = reference,
      cuda = str(self._device).startswith("cuda"),
      batch_size = self._params.get("fid_batch_size", 64), 
      fid = True,
      kid = True,
      isc = True,
      kid_subset_size = min(1000, num_images),         # must not exceed the number of samples
      samples_find_deep = True,
      verbose = False,
    )

    results = {
      "epoch" : epoch,
      "fid" : metrics["frechet_inception_distance"],
      "kid_mean" : metrics["kernel_inception_distance_mean"],
      "kid_std" : metrics["kernel_inception_distance_std"],
      "is_mean" : metrics["inception_score_mean"],
      "is_std" : metrics["inception_score_std"],
    }
    self._logger.info(f"epoch {epoch} | FID {results['fid']:.3f} | KID {results['kid_mean']:.5f} ± {results['kid_std']:.5f} | IS {results['is_mean']:.3f} ± {results['is_std']:.3f}")
    for key, value in results.items(): 
      if key != "epoch": 
        self._tblogger.add_scalar(f"metrics/{key}", value, epoch)

    log_path = os.path.join(self._params["image_folder"], "metrics.csv")
    write_header = not os.path.exists(log_path)
    with open(log_path, "a") as f:
      if write_header:
        f.write(",".join(results.keys()) + "\n")
      f.write(",".join(str(v) for v in results.values()) + "\n")
    return results


  @torch.no_grad()
  def sample_process(self):
    """
    Display the denoising process : num_display samples generated together, saved in <image_folder>/process as
      - process.gif : the grid of x_t going from noise to images (with the predicted x_0 next to it if show_pred_x0
                      and the sampler keeps it, i.e. 'edm_stochastic')
      - process_strip.png : a few samples (rows) at evenly spaced steps (columns)
      - samples.png : the final grid
    Noisy frames are divided by their std for display, otherwise the first frames are saturated noise.
    :return : None
    """
    folder = os.path.join(self._params["image_folder"], "process")
    os.makedirs(folder, exist_ok = True)
    num_display = self._params["num_display"]
    sampler_kwargs = self.sampler_kwargs()

    samples, trajectories, pred_x0 = self.sampling_fn(
      model = self.sampling_model(),
      shape = self.sample_shape(num_display),
      device = self._device,
      traj = True, 
      **sampler_kwargs, 
    )
    trajectories = trajectories.cpu()
    display = lambda x : x / x.flatten(1).std(dim = 1).clamp(min = 1.).view(-1, 1, 1, 1) # keep noisy frames in range
    num_rows = int(math.ceil(math.sqrt(num_display)))
    num_steps = trajectories.shape[0] - 1

    frames = []
    for i in self.frame_indices(trajectories.shape[0]):
      panels = [images_to_grid(display(trajectories[i]), num_rows)]
      if self._params["show_pred_x0"] and pred_x0 is not None:
        panels.append(images_to_grid(pred_x0[min(i, pred_x0.shape[0] - 1)].cpu(), num_rows))
      frames.append(
        label_frame(
          concat_horizontally(panels), 
          f"step {i} / {num_steps}", 
          self._params["gif_scale"]
        )
      )
    save_gif(frames, os.path.join(folder, "process.gif"), duration = self._params["gif_frame_duration"], hold_last = 1500)

    num_rows = min(8, num_display)
    columns = np.linspace(0, trajectories.shape[0] - 1, 10).round().astype(int)
    strip = torch.stack([display(trajectories[c][:num_rows]) for c in columns], dim = 1).flatten(0, 1) # (rows * cols, C, H, W), row major
    upscale(images_to_grid(strip, len(columns)), self._params["gif_scale"]).save(os.path.join(folder, "process_strip.png"))

    upscale(images_to_grid(samples.cpu(), int(math.ceil(math.sqrt(num_display)))), self._params["gif_scale"]).save(os.path.join(folder, "samples.png"))

  def get_inpainting_images(self, num_images):
    """
    The first num_images images of the validation set.
    :param num_images : how many images
    :return : tensor of shape (num_images, C, H, W) in [-1, 1], on self._device
    """
    images = []
    for batch, _ in self.val_generator:
      images.append(batch)
      if sum(b.shape[0] for b in images) >= num_images:
        break
    return torch.cat(images, dim = 0)[: num_images].to(self._device).float()

  @torch.no_grad()
  def sample_inpainting(self):
    """
    Fill in masked regions of validation images with edm_stochastic_sampler (replacement + RePaint resampling). 
    For every mask in inpainting_masks, saves in <image_folder>/inpainting
      - inpainting_<mask>.png : rows = original, masked input (grey = unknown), then num_inpaint_samples completions
      - inpainting_<mask>.gif : the same grid while it is being denoised
    :return : None
    """
    folder = os.path.join(self._params["image_folder"], "inpainting")
    os.makedirs(folder, exist_ok = True)
    num_images = self._params["num_inpaint_images"]
    num_completions = self._params["num_inpaint_samples"]
    sampler_kwargs = self.sampler_kwargs()

    images = self.get_inpainting_images(num_images) # (N, C, H, W)
    num_images = images.shape[0]
    for mask_type in self._params["inpainting_masks"]:
      mask = make_inpainting_mask(mask_type, images.shape, device = self._device) 
      x_known = images.repeat(num_completions, 1, 1, 1)
      mask_rep = mask.repeat(num_completions, 1, 1, 1)
      samples, trajectories, _ = self.edm_stochastic_sampler(
        model = self.sampling_model(),
        shape = x_known.shape,
        device = self._device,
        num_sampling_steps = sampler_kwargs["num_sampling_steps"], 
        solver_order = min(sampler_kwargs["solver_order"], 2), 
        sigma_min = sampler_kwargs["sigma_min"] if sampler_kwargs["sigma_min"] is not None else 0.002, 
        sigma_max = sampler_kwargs["sigma_max"] if sampler_kwargs["sigma_max"] is not None else 80., 
        rho = sampler_kwargs["rho"], 
        S_churn = sampler_kwargs["S_churn"], 
        S_min = sampler_kwargs["S_min"], 
        S_max = sampler_kwargs["S_max"], 
        S_noise = sampler_kwargs["S_noise"], 
        x_known = x_known,
        mask = mask_rep,
        resample_steps = self._params["resample_steps"],
      )

      masked_input = (images * mask).cpu() # unknown pixels -> 0, i.e. grey in [-1, 1]
      grid_images = torch.cat([images.cpu(), masked_input, samples.clamp(-1., 1.).cpu()], dim = 0) # rows of num_images
      upscale(images_to_grid(grid_images, num_images), self._params["gif_scale"]).save(os.path.join(folder, f"inpainting_{mask_type}.png"))

      if self._params["save_gif"]:
        frames = []
        num_steps = trajectories.shape[0] - 1
        for i in self.frame_indices(trajectories.shape[0]):
          step = trajectories[i]
          step = step / step.flatten(1).std(dim = 1).clamp(min = 1.).view(-1, 1, 1, 1)
          grid_images = torch.cat([images.cpu(), masked_input, step], dim = 0)
          frames.append(label_frame(images_to_grid(grid_images, num_images), f"{mask_type}  step {i} / {num_steps}", self._params["gif_scale"]))
        save_gif(frames, os.path.join(folder, f"inpainting_{mask_type}.gif"), duration = self._params["gif_frame_duration"], hold_last = 1500)


'''
===============================================
  Image grid and gif helpers
===============================================
'''

def images_to_grid(images, nrow, padding = 2):
  """
  Turn a batch of images into one picture.
  :param images : tensor of shape (N, C, H, W) in [-1, 1]
  :param nrow : images per row
  :param padding : pixels between images
  :return : PIL image of the grid, grayscale images converted to RGB
  """
  images = ((images.float() + 1.0) / 2.0).clamp(0.0, 1.0)
  if images.shape[1] == 1:
    images = images.repeat(1, 3, 1, 1)
  grid = make_grid(images, nrow = nrow, padding = padding, pad_value = 1.0) # (3, H', W'), white borders
  return Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def concat_horizontally(panels, gap = 8):
  """
  Put PIL images side by side with a white gap.
  :param panels : list of PIL images
  :param gap : pixels between two images
  :return : PIL image
  """
  width = sum(p.width for p in panels) + gap * (len(panels) - 1)
  canvas = Image.new("RGB", (width, max(p.height for p in panels)), (255, 255, 255))
  x = 0
  for p in panels:
    canvas.paste(p, (x, 0))
    x += p.width + gap
  return canvas


def upscale(image, scale):
  """
  Nearest-neighbour upscaling, so small images (e.g. 32 x 32) stay sharp in the gif.
  :param image : PIL image
  :param scale : integer factor, 1 = unchanged
  :return : PIL image
  """
  return image if scale == 1 else image.resize((image.width * scale, image.height * scale), Image.NEAREST)


def label_frame(image, text, scale = 1):
  """
  Upscale a frame and write a label (e.g. the step) in a white band underneath.
  :param image : PIL image
  :param text : the label
  :param scale : integer upscaling factor
  :return : PIL image
  """
  from PIL import ImageDraw
  image = upscale(image, scale)
  canvas = Image.new("RGB", (image.width, image.height + 20), (255, 255, 255))
  canvas.paste(image, (0, 0))
  ImageDraw.Draw(canvas).text((6, image.height + 4), text, fill = (90, 90, 90))
  return canvas


def save_gif(frames, path, duration = 40, hold_last = 1000):
  """
  Save frames as a looping gif.
  :param frames : list of PIL images
  :param path : output file
  :param duration : milliseconds per frame
  :param hold_last : milliseconds the final frame is shown before the gif loops
  :return : None
  """
  durations = [duration] * (len(frames) - 1) + [hold_last]
  frames[0].save(path, save_all = True, append_images = frames[1:], duration = durations, loop = 0)


def make_inpainting_mask(mask_type, shape, device = "cpu", seed = 0):
  """
  :param mask_type : "center", "left_half", "right_half", "top_half", "bottom_half", "outpaint", "random_boxes" or "random_pixels"
  :param shape : (N, C, H, W) of the images
  :return : float mask of shape (N, 1, H, W), 1 = known pixel, 0 = pixel to generate
  """
  N, _, H, W = shape
  mask = torch.ones(N, 1, H, W, device = device)
  generator = torch.Generator().manual_seed(seed)
  if mask_type == "center": # hide the central square (half the width and height)
    mask[:, :, H // 4 : 3 * H // 4, W // 4 : 3 * W // 4] = 0
  elif mask_type == "left_half":
    mask[:, :, :, : W // 2] = 0
  elif mask_type == "right_half":
    mask[:, :, :, W // 2 :] = 0
  elif mask_type == "top_half":
    mask[:, :, : H // 2, :] = 0
  elif mask_type == "bottom_half":
    mask[:, :, H // 2 :, :] = 0
  elif mask_type == "outpaint": # only the central square is known
    mask.zero_()
    mask[:, :, H // 4 : 3 * H // 4, W // 4 : 3 * W // 4] = 1
  elif mask_type == "random_boxes": # 3 random boxes of 1/4 to 1/2 the image size per image
    for n in range(N):
      for _ in range(3):
        h = int(torch.randint(H // 4, H // 2 + 1, (1,), generator = generator))
        w = int(torch.randint(W // 4, W // 2 + 1, (1,), generator = generator))
        top = int(torch.randint(0, H - h + 1, (1,), generator = generator))
        left = int(torch.randint(0, W - w + 1, (1,), generator = generator))
        mask[n, :, top : top + h, left : left + w] = 0
  elif mask_type == "random_pixels": # keep 20 % of the pixels
    mask = (torch.rand(N, 1, H, W, generator = generator) < 0.2).float().to(device)
  else:
    raise ValueError(f"unknown mask type: {mask_type}")
  return mask

