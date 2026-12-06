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
sns.set_style("darkgrid")

def to_float(value):
  """
  :param value : a python number or a 0-d tensor (possibly on the GPU)
  :return : the value as a python float, so that it can be logged or written to CSV
  """
  return value.item() if torch.is_tensor(value) else float(value)


class AverageMeter(object):
  """
  Running average of a scalar (e.g. the loss over an epoch).
  """
  def __init__(self):
    self.reset()

  def reset(self):
    self.sum = 0.0
    self.count = 0
    self.avg = 0.0

  def update(self, value, n = 1):
    self.sum += to_float(value) * n
    self.count += n
    self.avg = self.sum / self.count


class Runner(ABC):
  """
  Base runner : model, optimiser, learning rate schedule, EMA, diffusion, training loop and checkpoints.
  A subclass provides the data : init_data() (train / val generators) and prepare_batch().
  """
  def __init__(self, params, logger, tblogger):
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
    :return : the optimiser named by params['optimizer'] over all model parameters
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
    Calls the selection of learning rate function.
    """
    self._lr_scheduler = self.get_lr_fn()

  def get_lr_fn(self):
    """
    :return : a torch learning rate scheduler, selected by params['learning_rate_fn']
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
    """
    if self._params["learning_rate_type"] == mode:
      self._lr_scheduler.step()
      self._params["learning_rate"] = self._lr_scheduler.get_last_lr()[0]
      self._tblogger.add_scalar("learning_rate/lr", self._params["learning_rate"], epoch_step) # log the new value

  def ema_helper_init(self):
    """
    Creates the EMA helper and a frozen copy of the model that holds the averaged weights.
    """
    self._ema_helper = EMAHelper(mu = self._params["ema_rate"])
    self._ema_model = copy.deepcopy(self._model).eval().requires_grad_(False)

  def init_algo(self):
    """
    Creates the Gaussian diffusion process.
    """
    self.gaussian_diffusion = GaussianDiffusion(
      noise_schedule = self._params["noise_scheduler"],
      num_diffusion_steps = self._params["diffusion_num_timesteps"],
      num_sampling_steps = self._params.get("num_sampling_steps", self._params["diffusion_num_timesteps"]),
      cfg_scale = self._params.get("cfg_scale", 1.0),
      obj = self._params.get("obj", "eps"),
      clipped_denoiser = self._params.get("clipped_denoiser", True),
    )

  def sampling_timesteps(self, batch_size: int) -> torch.Tensor:
    """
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
    return os.path.join(self._params["model_prefix"], "models", "model_ckpt.pth.tar")

  def save_checkpoint(self, epoch):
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

  def train_one_epoch(self):
    """Trains for a number of steps before evaluation."""
    for index, (x_data, _) in enumerate(self.train_generator):
      self._optimizer_fn.zero_grad()
      noise = torch.randn_like(x_data)

      # sampling the timesteps
      timesteps = self.sampling_timesteps(batch_size)

      #sample x_t from q(x_t | x_0) = N(sqrt(alpha_bar) * x_0, (1 - alpha_bar) * I)
      x_t = self.gaussian_diffusion.q_sample(x_start = x_data, timesteps = timesteps, gaussian_noise = noise)

      # model prediction and loss computation
      loss = self.gaussian_diffusion.loss_fn(
        model = self._model, 
        x_t = x_t, 
        timesteps = timesteps, 
        x_start = x_data, 
        noise = noise
      )
      loss.backward() 

      self._optimizer_fn.step() # update the weights 
      self.update_learning_rate(self._global_step, mode = 'stepwise') # change the learning rate in case we getting closer to the local optima
      self.train_losses.update(loss.item())
      self._tblogger.add_scalar('Loss/train', loss.item(), self.curr_epoch)
      self._ema_helper.update_ema(self._ema_model, self._model, step_start_ema = self._params['step_start_ema']) # store EMA weights for higher-quality sampling 
      self._global_step += 1
      # Logging 
      if index % 100 == 0:
        self._logger.info(f"Train objective stats : epoch {self.curr_epoch} | step {index} | avg_loss : {self.train_losses.avg} | learning_rate : {self._params['learning_rate']}")
      del loss, trajectory, trajectory_dct, trajectory_dct_mod, trajectory_np

    self._logger.info('>>> Epoch: {} | Time: {:.2f} | Train Loss: {} | Learning Rate : {:.5f}'.format(
      self.curr_epoch, 
      time.time() - self.start_time, 
      self.train_losses.avg, 
      self._lr_scheduler.get_last_lr()[0])
    )

  @torch.no_grad()
  def eval_one_epoch(self):
    for (trajectory_np, _) in self.val_generator:
      trajectory, trajectory_dct, trajectory_dct_mod, batch_size = self.prepare_batch(trajectory_np, self._params['mod_test'])

      num_samples = self._params['num_samples']

      trajectory_dct = self.repeat_for_samples(trajectory_dct, num_samples)
      trajectory_dct_mod = self.repeat_for_samples(trajectory_dct_mod, num_samples)

      noise = torch.randn_like(trajectory_dct)

      timesteps = self.sampling_timesteps(batch_size)
      timesteps = timesteps.unsqueeze(1).repeat(1, num_samples).view(-1)

      x_t = self.gaussian_diffusion.q_sample(
        x_start = trajectory_dct,
        timesteps = timesteps,
        gaussian_noise = noise
      )

      pred_noise = self._model(x_t, timesteps, trajectory_dct_mod)
      loss = F.mse_loss(pred_noise, noise, reduction = 'none')  # [b * num_samples, dct_channels, pose_dim]
      loss = loss.contiguous().view(batch_size, num_samples, loss.shape[-2], loss.shape[-1])

      loss = reduce(loss, 'b k d c -> b k', 'mean')
      loss = reduce(loss, 'b k -> b', 'min')
      loss = loss.mean()

      self.val_losses.update(loss.item())
      self._tblogger.add_scalar('Loss/val', loss.item(), self.curr_epoch)
      del loss, trajectory, trajectory_dct, trajectory_dct_mod, trajectory_np

    self._logger.info('>>> Epoch: {} | Time: {:.2f} | Val Loss: {}'.format(
        self.curr_epoch, time.time() - self.start_time, self.val_losses.avg))


  def train(self):
    """
    Main training loop : train, evaluate and update the learning rate every epoch, saving checkpoints periodically.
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

    # save the last one
    self.save_checkpoint(e)

  '''
  ===============================================
    Sampling for display and evaluation
  ===============================================
  '''

  def sampling_model(self):
    """
    The EMA model (it already holds the averaged weights), in eval mode.
    """
    return self._ema_model.eval()

  def sample_shape(self, batch_size):
    return (batch_size, self._params["in_channels"], self._params["image_size"], self._params["image_size"])

  def sample_fid(self):
    """
    Generate num_fid_samples images with the EMA weights and save each one as a png, for FID / KID / IS.
    No intermediate steps are kept, so this is the fast path for large numbers of images.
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
        out, _ = self.gaussian_diffusion.sampling(
          model = model, 
          shape = self.sample_shape(batch_size), 
          device = self._device,
          num_sampling_steps = self._params["num_sampling_steps"], 
        )
        for image in out["sample"].cpu():
          np_img = np.array(self.inverse_data_transform(image))
          if np_img.ndim == 3 and np_img.shape[2] == 3:
            np_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR) # cv2 expects BGR
          cv2.imwrite(os.path.join(folder, f"{img_id}.png"), np_img)
          img_id += 1

  @torch.no_grad()
  def sample_process(self):
    """
    Display the denoising process : num_display samples generated together, saved as
      - process.gif : the grid of x_t going from noise to images (with the predicted x_0 next to it if show_pred_x0)
      - process_strip.png : a few samples (rows) at evenly spaced steps (columns)
      - samples.png : the final grid
    """
    folder = os.path.join(self._params["image_folder"], "process")
    os.makedirs(folder, exist_ok = True)
    num_display = self._params["num_display"]
    num_steps = len(self.gaussian_diffusion.get_sampling_timesteps(self.gaussian_diffusion.sampler))
    steps = max(1, num_steps // self._params["num_gif_frames"])

    out, trajectories = self.gaussian_diffusion.sampling(
      model = self.sampling_model(),
      shape = self.sample_shape(num_display),
      device = self._device,
      num_sampling_steps = steps,
      return_trajectory = True
    )
    num_rows = int(math.ceil(math.sqrt(num_display)))


    frames = []
    for step in trajectories:
      panels = [images_to_grid(step["sample"], num_rows)]
      if self._params["show_pred_x0"]:
        panels.append(images_to_grid(step["pred_x0"], num_rows))
      frames.append(
        label_frame(
          concat_horizontally(panels), 
          f"t = {step['t']}", 
          self._params["gif_scale"]
        )
      )
    save_gif(frames, os.path.join(folder, "process.gif"), duration = self._params["gif_frame_duration"], hold_last = 1500)


    num_rows = min(8, num_display)
    columns = np.linspace(0, len(trajectories) - 1, 10).round().astype(int)
    strip = torch.stack([trajectories[c]["sample"][:num_rows] for c in columns], dim = 1).flatten(0, 1) # (rows * cols, C, H, W), row major
    upscale(images_to_grid(strip, len(columns)), self._params["gif_scale"]).save(os.path.join(folder, "process_strip.png"))

    upscale(images_to_grid(out["sample"].cpu(), num_rows), self._params["gif_scale"]).save(os.path.join(folder, "samples.png"))

  def get_inpainting_images(self, num_images):
    """
    The first num_images images of the validation set, in [-1, 1], on self._device.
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
    Fill in masked regions of validation images. For every mask in inpainting_masks, saves
      - inpainting_<mask>.png : rows = original, masked input (grey = unknown), then num_inpaint_samples completions
      - inpainting_<mask>.gif : the same grid while it is being denoised
    """
    folder = os.path.join(self._params["image_folder"], "inpainting")
    os.makedirs(folder, exist_ok = True)
    num_images = self._params["num_inpaint_images"]
    num_completions = self._params["num_inpaint_samples"]
    num_steps = len(self.gaussian_diffusion.get_sampling_timesteps(self.gaussian_diffusion.sampler))
    stride = max(1, num_steps // self._params["num_gif_frames"])

    images = self.get_inpainting_images(num_images) # (N, C, H, W)
    num_images = images.shape[0]
    for mask_type in self._params["inpainting_masks"]:
      mask = make_inpainting_mask(mask_type, images.shape, device = self._device) 
      x_known = images.repeat(num_completions, 1, 1, 1)
      mask_rep = mask.repeat(num_completions, 1, 1, 1)
      out, trajectories = self.gaussian_diffusion.sampling(
        model = self.sampling_model(),
        shape = x_known.shape,
        device = self._device,
        x_known = x_known,
        mask = mask_rep,
        resample_steps = self._params["resample_steps"],
        return_trajectory = self._params["save_gif"],
        num_sampling_steps = stride,
      )

      masked_input = (images * mask).cpu() # unknown pixels -> 0, i.e. grey in [-1, 1]
      grid_images = torch.cat([images.cpu(), masked_input, out["sample"].cpu()], dim = 0) # rows of num_images
      upscale(images_to_grid(grid_images, num_images), self._params["gif_scale"]).save(os.path.join(folder, f"inpainting_{mask_type}.png"))

      if self._params["save_gif"]:
        frames = []
        for step in trajectories:
          grid_images = torch.cat([images.cpu(), masked_input, step["sample"]], dim = 0)
          frames.append(label_frame(images_to_grid(grid_images, num_images), f"{mask_type}  t = {step['t']}", self._params["gif_scale"]))
        save_gif(frames, os.path.join(folder, f"inpainting_{mask_type}.gif"), duration = self._params["gif_frame_duration"], hold_last = 1500)


'''
===============================================
  Image grid and gif helpers
===============================================
'''

def images_to_grid(images, nrow, padding = 2):
  """
  :param images : tensor of shape (N, C, H, W) in [-1, 1]
  :return : PIL image of the grid (nrow images per row), grayscale images converted to RGB
  """
  images = ((images.float() + 1.0) / 2.0).clamp(0.0, 1.0)
  if images.shape[1] == 1:
    images = images.repeat(1, 3, 1, 1)
  grid = make_grid(images, nrow = nrow, padding = padding, pad_value = 1.0) # (3, H', W'), white borders
  return Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def concat_horizontally(panels, gap = 8):
  """
  Put PIL images side by side with a white gap.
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
  """
  return image if scale == 1 else image.resize((image.width * scale, image.height * scale), Image.NEAREST)


def label_frame(image, text, scale = 1):
  """
  Upscale a frame and write a label (e.g. the timestep) in a white band underneath.
  """
  from PIL import ImageDraw
  image = upscale(image, scale)
  canvas = Image.new("RGB", (image.width, image.height + 20), (255, 255, 255))
  canvas.paste(image, (0, 0))
  ImageDraw.Draw(canvas).text((6, image.height + 4), text, fill = (90, 90, 90))
  return canvas


def save_gif(frames, path, duration = 40, hold_last = 1000):
  """
  :param frames : list of PIL images
  :param duration : milliseconds per frame
  :param hold_last : milliseconds the final frame is shown before the gif loops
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
