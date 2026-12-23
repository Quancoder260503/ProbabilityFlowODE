import os
import sys
import argparse
import logging
import yaml
import random
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from DiffusionRunner import Runner


def str2bool(value):
  """
  Parse yes / no style strings into a bool (argparse's type = bool treats any non-empty string as True).
  :param value : a bool or a string such as yes / no, true / false, 1 / 0
  :return : the bool
  """
  if isinstance(value, bool):
    return value
  lowered = str(value).lower()
  if lowered in {"yes", "true", "t", "1", "y"}:
    return True
  if lowered in {"no", "false", "f", "0", "n"}:
    return False
  raise argparse.ArgumentTypeError(f"Boolean value expected, got {value}")


def get_parser():
  """
  Every setting of a run, grouped as experiment, data, optimisation, model, EDM, sampling, display and evaluation.
  :return : the argparse.ArgumentParser
  """
  parser = argparse.ArgumentParser()

  ## Experiment
  parser.add_argument("--model_version", type = str, required = True)
  parser.add_argument("--doc", type = str, required = True, help = "name of the run folder for logs and checkpoints")
  parser.add_argument("--config", default = None, type = str, required = False, help = "optional yaml file, its values override the defaults below")
  parser.add_argument("--mode", default = "train", type = str, required = False, choices = ["train", "sample_process", "sample_inpainting", "compute_metrics", "sample_fid"], help = "what __main__ runs")
  parser.add_argument("--resume_training", default = False, type = str2bool, required = False)
  parser.add_argument("--device", default = "cuda", type = str, required = False)
  parser.add_argument("--seed", default = 0, type = int, required = False, help = "global torch / numpy seed")
  parser.add_argument("--path", default = "", type = str, required = False, help = "project folder (datasets, fid_stats, experiments)")
  parser.add_argument("--model_prefix", default = None, type = str, required = False, help = "run folder, checkpoints go to <model_prefix>/models (default : <path>/experiments/<doc>)")
  parser.add_argument("--log_folder", default = None, type = str, required = False, help = "text log and tensorboard events (default : <model_prefix>/logs)")

  ## Data
  parser.add_argument("--dataset", default = "MNIST", type = str, required = False, choices = ["MNIST", "CIFAR10", "CIFAR100", "LSUN", "Flowers102", "CelebA", "ImageFolder"])
  parser.add_argument("--lsun_category", default = "church_outdoor", type = str, required = False, help = "LSUN scene, e.g. church_outdoor, bedroom")
  parser.add_argument("--download", default = True, type = str2bool, required = False, help = "whether to download the dataset if missing")
  parser.add_argument("--image_size", default = 32, type = int, required = False)
  parser.add_argument("--batch_size", default = 64, type = int, required = False)
  parser.add_argument("--num_workers", default = 8, type = int, required = False)
  parser.add_argument("--random_flip", default = False, type = str2bool, required = False)
  parser.add_argument("--mod_train", default = None, type = str, required = False, help = "passed to prepare_batch during training")
  parser.add_argument("--mod_test", default = None, type = str, required = False, help = "passed to prepare_batch during evaluation")
  parser.add_argument("--num_classes", default = 0, type = int, required = False)

  ## Optimization
  parser.add_argument("--optimizer", default = "AdamW", type = str, required = False, choices = ["AdamW", "Adam", "RMSProp", "SGD"])
  parser.add_argument("--learning_rate", default = 1e-4, type = float, required = False)
  parser.add_argument("--weight_decay", default = 1e-5, type = float, required = False)
  parser.add_argument("--betas", default = [0.9, 0.999], nargs = 2, type = float, required = False, help = "Adam betas, e.g. --betas 0.9 0.999")
  parser.add_argument("--max_grad", default = 1.0, type = float, required = False, help = "gradient clipping norm")
  parser.add_argument("--max_epochs", "--num_training_epochs", dest = "max_epochs", default = 500, type = int, required = False)
  parser.add_argument("--snapshot_saving_steps", default = 10, type = int, required = False, help = "save a checkpoint every N epochs")
  parser.add_argument("--save_metrics", default = 50, type = int, required = False, help = "run compute_metrics (FID / KID / IS) every N epochs")

  ## Learning rate schedule
  parser.add_argument("--learning_rate_fn", default = "decay", type = str, required = False, choices = ["step", "exponential", "linear", "decay", "milestones"])
  parser.add_argument("--learning_rate_type", default = "epochwise", type = str, required = False, choices = ["epochwise", "stepwise"], help = "step the scheduler every epoch or every training step")
  parser.add_argument("--end_learning_rate", default = 1e-5, type = float, required = False, help = "final learning rate for 'decay'")
  parser.add_argument("--lr_step_size", default = 100, type = int, required = False, help = "period for 'step'")
  parser.add_argument("--step_gamma", default = 0.5, type = float, required = False, help = "factor for 'step'")
  parser.add_argument("--exp_gamma", default = 0.99, type = float, required = False, help = "factor for 'exponential'")
  parser.add_argument("--milestones", default = [250, 400], nargs = "+", type = int, required = False, help = "epochs for 'milestones'")
  parser.add_argument("--milestone_gamma", default = 0.1, type = float, required = False, help = "factor for 'milestones'")

  ## EMA
  parser.add_argument("--ema_rate", default = 0.999, type = float, required = False)
  parser.add_argument("--step_start_ema", default = 2000, type = int, required = False, help = "the EMA model copies the weights for the first N steps")

  ## Model
  parser.add_argument("--karras_model_weight", default = None, type = str, required = False, help = "View karras_weights folder and select the model weight corresponding to the chosen dataset") 
  parser.add_argument("--model_architecture", default = "unet", type = str, required = False, choices = ["unet", "karras_net"])
  parser.add_argument("--in_channels", default = 3, type = int, required = False, help = "image channels (1 for MNIST, 3 for RGB)")
  parser.add_argument("--model_channels", default = 64, type = int, required = False, help = "base channel count, must be divisible by 32 (GroupNorm)")
  parser.add_argument("--out_channels", default = 3, type = int, required = False, help = "output channels, equal to in_channels")
  parser.add_argument("--num_residual_blocks", default = 1, type = int, required = False)
  parser.add_argument("--attention_resolutions", "--attention_resolution", dest = "attention_resolutions", default = [2, 4, 8], nargs = "+", type = int, required = False, help = "downsampling rates with attention, e.g. --attention_resolutions 2 4 8")
  parser.add_argument("--channel_mult", default = [1, 2, 4, 8], nargs = "+", type = int, required = False, help = "e.g. --channel_mult 1 2 4 8")
  parser.add_argument("--dropout", default = 0.1, type = float, required = False)
  parser.add_argument("--conv_resample", default = True, type = str2bool, required = False)
  parser.add_argument("--dims", default = 2, type = int, required = False)
  parser.add_argument("--num_attention_heads", default = 8, type = int, required = False)
  parser.add_argument("--use_scale_shift_norm", default = True, type = str2bool, required = False, help = "use AdaGN (scale and shift from the time embedding)")
  parser.add_argument("--residual_block_up_down", default = True, type = str2bool, required = False)
  parser.add_argument("--embedding_to_model_dim_ratio", default = 8, type = int, required = False)

  ## Model : spatial transformer (cross attention on a context), see Unet.__init__
  parser.add_argument("--use_spatial_transformer", default = False, type = str2bool, required = False, help = "SpatialTransformer instead of AttentionBlock, needs a context")
  parser.add_argument("--train_with_context", default = False, type = str2bool, required = False, help = "must equal use_spatial_transformer")
  parser.add_argument("--transformer_model_dim", default = 256, type = int, required = False)
  parser.add_argument("--transformer_context_dim", default = 256, type = int, required = False)
  parser.add_argument("--transformer_num_layers", default = 2, type = int, required = False)
  parser.add_argument("--transformer_num_heads", default = 4, type = int, required = False)
  parser.add_argument("--transformer_dims_per_head", default = 64, type = int, required = False)
  parser.add_argument("--transformer_ffn_dim", default = 2048, type = int, required = False)
  parser.add_argument("--bias_term", default = False, type = str2bool, required = False, help = "bias in the q / k / v projections")
  parser.add_argument("--gated_feedforward", default = True, type = str2bool, required = False, help = "GeGLU feed-forward in the transformer blocks")

  ## Diffusion (DDPM / DDIM)
  parser.add_argument("--diffusion_num_timesteps", "--diffusion_num_time_steps", dest = "diffusion_num_timesteps", default = 300, type = int, required = False, help = "number of noising / denoising timesteps")
  parser.add_argument("--noise_scheduler", default = "cosine", type = str, required = False, choices = ["linear", "cosine", "sqrt", "sigmoid"])
  parser.add_argument("--timesteps_sampling", default = "antithetic_sampling", type = str, required = False, choices = ["antithetic_sampling", "uniform_time_sampling"])
  parser.add_argument("--obj", default = "eps", type = str, required = False, choices = ["eps", "score_fn", "edm"], help = "network output : the noise, sigma_t^2 * score, or EDM's preconditioned F_theta")
  parser.add_argument("--num_samples", default = 1, type = int, required = False, help = "k for the best-of-k training loss (1 = standard loss)")

  ## EDM (Karras et al. 2022) : training noise distribution and preconditioning
  parser.add_argument("--sigma_data", default = 0.5, type = float, required = False, help = "std of the data, used in c_in / c_out / c_skip and the loss weight")
  parser.add_argument("--P_mean", default = -1.2, type = float, required = False, help = "mean of log(sigma) during training")
  parser.add_argument("--P_std", default = 1.2, type = float, required = False, help = "std of log(sigma) during training")
  parser.add_argument("--c_noise_scale", default = 1000.0, type = float, required = False, help = "the network gets c_noise.flatten() * c_noise_scale as its timestep")

  ## EDM sampling : discretization, schedule, scaling and solver
  parser.add_argument("--sigma_min", default = 0.002, type = float, required = False)
  parser.add_argument("--sigma_max", default = 80.0, type = float, required = False)
  parser.add_argument("--epsilon_s", default = 1e-3, type = float, required = False, help = "smallest t of the vp discretization")
  parser.add_argument("--rho", default = 7.0, type = float, required = False, help = "time step exponent of the EDM discretization")
  parser.add_argument("--discretization", default = "edm", type = str, required = False, choices = ["edm", "vp", "ve"], help = "how the sigma grid is spaced")
  parser.add_argument("--schedule", default = "linear", type = str, required = False, choices = ["linear", "vp", "ve"], help = "sigma(t) : linear (EDM, sigma = t), vp or ve")
  parser.add_argument("--scaling", default = "none", type = str, required = False, choices = ["none", "vp"], help = "s(t) : none (EDM) or vp")
  parser.add_argument("--solver_order", default = 2, type = int, required = False, choices = [1, 2, 3, 4], help = "1 = Euler, 2 = Heun, 3 and 4 = higher order Runge-Kutta (fast_edm only)")
  parser.add_argument("--radian_space", default = False, type = str2bool, required = False, help = "integrate the probability flow ODE in omega (angle) space, omega = arctan(sigma / sigma_data)")
  parser.add_argument("--S_churn", default = 0.0, type = float, required = False, help = "stochasticity of the EDM sampler (0 = deterministic ODE)")
  parser.add_argument("--S_min", default = 0.0, type = float, required = False)
  parser.add_argument("--S_max", default = float("inf"), type = float, required = False)
  parser.add_argument("--S_noise", default = 1.0, type = float, required = False)

  ## Sampling
  parser.add_argument("--sampler", default = "edm", type = str, required = False, choices = ["edm", "fast_edm", "edm_stochastic"], help = "edm : Euler / Heun ODE, fast_edm : Runge-Kutta in omega space, edm_stochastic : EDM Algorithm 2 with S_churn")
  parser.add_argument("--num_sampling_steps", default = 18, type = int, required = False, help = "number of noise levels of the EDM samplers")
  parser.add_argument("--multistep", default = False, type = str2bool, required = False, help = "usage of multistep sampler?")
  parser.add_argument("--cfg_scale", default = 1.0, type = float, required = False, help = "classifier-free guidance weight, 1.0 = no guidance")
  parser.add_argument("--clipped_denoiser", default = True, type = str2bool, required = False, help = "clip the predicted x_0 to [-1, 1] while sampling")
  parser.add_argument("--num_fid_samples", default = 50000, type = int, required = False, help = "number of images generated by sample_fid")
  parser.add_argument("--sampling_batch_size", default = 5, type = int, required = False)
  parser.add_argument("--image_folder", default = None, type = str, required = False, help = "generated images (default : <model_prefix>/gen_image)")
  parser.add_argument("--save_gif", default = True, type = str2bool, required = False, help = "save the denoising process of the inpainting grids as gifs")
  parser.add_argument("--centroid", default = False, type = str2bool, required = False, help = "discritize using centroid ?")
  parser.add_argument("--corrector", default = False, type = str2bool, required = False, help = "using PECE ODE ?") 

  
  ## Display (sample_process) and inpainting (sample_inpainting)
  parser.add_argument("--num_display", default = 64, type = int, required = False, help = "number of samples in the process grid")
  parser.add_argument("--show_pred_x0", default = True, type = str2bool, required = False, help = "show the predicted x_0 next to x_t in process.gif")
  parser.add_argument("--num_gif_frames", default = 100, type = int, required = False, help = "approximate number of frames per gif")
  parser.add_argument("--gif_frame_duration", default = 40, type = int, required = False, help = "milliseconds per gif frame")
  parser.add_argument("--gif_scale", default = 2, type = int, required = False, help = "nearest-neighbour upscaling of grids and gifs")
  parser.add_argument("--inpainting_masks", default = ["right_half", "center", "random_boxes"], nargs = "+", type = str, required = False,
    choices = ["center", "left_half", "right_half", "top_half", "bottom_half", "outpaint", "random_boxes", "random_pixels"])
  parser.add_argument("--num_inpaint_images", default = 8, type = int, required = False, help = "validation images to inpaint (grid columns)")
  parser.add_argument("--num_inpaint_samples", default = 4, type = int, required = False, help = "completions per image (grid rows)")
  parser.add_argument("--resample_steps", default = 1, type = int, required = False, help = "RePaint resampling per step (1 = plain replacement, DDPM only)")

  ## Evaluation (compute_metrics)
  parser.add_argument("--metrics", default = ["fid", "kid", "is", "precision_recall", "density_coverage"], nargs = "+", type = str, required = False,
    choices = ["fid", "kid", "is", "precision_recall", "density_coverage"])
  parser.add_argument("--fid_seed", default = 0, type = int, required = False, help = "torch seed before generating the FID images, so epochs are comparable")
  parser.add_argument("--fid_reference_folder", default = None, type = str, required = False, help = "folder of real pngs; wins over fid_reference_dataset")
  parser.add_argument("--fid_reference_dataset", default = "cifar10-train", type = str, required = False, help = "torch-fidelity registered input, e.g. cifar10-train")
  parser.add_argument("--fid_stats_path", default = None, type = str, required = False, help = "precomputed reference statistics (default : <path>/fid_stats)")
  parser.add_argument("--fid_batch_size", default = 64, type = int, required = False, help = "batch size of the inception network")
  parser.add_argument("--num_fid_real", "--num_fid_real_samples", dest = "num_fid_real", default = 50000, type = int, required = False, help = "number of real images for the reference statistics")
  parser.add_argument("--max_knn_samples", default = 10000, type = int, required = False, help = "cap on images for precision / recall / density / coverage (k-NN is O(N^2))")
  parser.add_argument("--nearest_k", default = 5, type = int, required = False, help = "k for precision / recall / density / coverage")

  return parser


def parse_args(argv = None):
  """
  Parse the command line. If --config is given, its yaml values replace the defaults,
  and anything typed on the command line still wins.
  :param argv : list of strings, None = sys.argv
  :return : the argparse.Namespace, with model_prefix, log_folder, image_folder and fid_stats_path filled in
  """
  parser = get_parser()
  args, _ = parser.parse_known_args(argv)

  if args.config is not None:
    with open(args.config, "r") as f:
      config = yaml.safe_load(f) or {}
    unknown = set(config) - set(vars(args))
    assert not unknown, f"unknown keys in {args.config}: {sorted(unknown)}"
    parser.set_defaults(**config)

  args = parser.parse_args(argv)
  if args.model_prefix is None:
    args.model_prefix = os.path.join(args.path, "experiments", args.doc)
  if args.log_folder is None:
    args.log_folder = os.path.join(args.model_prefix, "logs")
  if args.image_folder is None:
    args.image_folder = os.path.join(args.model_prefix, "gen_image")
  if args.fid_stats_path is None:
    args.fid_stats_path = os.path.join(args.path, "fid_stats")

  assert args.out_channels == args.in_channels, "out_channels must equal in_channels (the network predicts the noise)"
  assert args.model_channels % 32 == 0, "model_channels must be divisible by 32 (GroupNorm with 32 groups)"
  assert args.use_spatial_transformer == args.train_with_context, "use_spatial_transformer and train_with_context must match"
  assert args.sigma_min < args.sigma_max, "sigma_min must be smaller than sigma_max"
  return args


def get_params(args):
  """
  :param args : the argparse.Namespace from parse_args
  :return : the dict of settings used by the Runner, i.e. Runner(get_params(args), logger, tblogger)
  """
  return vars(args).copy()


def get_logger(log_folder, name = "diffusion"):
  """
  :param log_folder : folder of stdout.txt, created if missing
  :param name : name of the logger
  :return : a logger writing both to the console and to <log_folder>/stdout.txt
  """
  os.makedirs(log_folder, exist_ok = True)
  logger = logging.getLogger(name)
  logger.setLevel(logging.INFO)
  logger.handlers.clear()
  formatter = logging.Formatter("%(levelname)s - %(filename)s - %(asctime)s - %(message)s")
  for handler in [logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(log_folder, "stdout.txt"))]:
    handler.setFormatter(formatter)
    logger.addHandler(handler)
  return logger


if __name__  == '__main__' :
  args = parse_args()

  random.seed(args.seed)
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)

  os.makedirs(args.model_prefix, exist_ok = True)
  os.makedirs(args.image_folder, exist_ok = True)
  with open(os.path.join(args.model_prefix, "config.yml"), "w") as f:
    yaml.safe_dump(get_params(args), f) # the exact settings of this run, reusable with --config

  logger = get_logger(args.log_folder)
  tblogger = SummaryWriter(log_dir = os.path.join(args.log_folder, "tensorboard"))
  logger.info(f"[INFO] Run {args.doc} ({args.model_version}) | mode : {args.mode} | device : {args.device}")

  runner = Runner(get_params(args), logger, tblogger)
  try:
    if args.mode == "train":
      runner.train()
    elif args.mode == "sample_process":
      state = torch.load(runner.checkpoint_path(), map_location = runner._device)
      runner._ema_model.load_state_dict(state["ema_model"])
      runner.sample_process()
    elif args.mode == "sample_inpainting":
      runner.sample_inpainting()
    elif args.mode == "compute_metrics":
      state = torch.load(runner.checkpoint_path(), map_location = runner._device)
      runner._ema_model.load_state_dict(state["ema_model"])
      runner._logger.info(f"[INFO] Loading EMA Checkpoint")
      runner.compute_metrics(runner._epoch)
    elif args.mode == "sample_fid": 
      if runner._params['model_architecture'] != 'karras_net': 
        state = torch.load(runner.checkpoint_path(), map_location = runner._device)
        runner._ema_model.load_state_dict(state["ema_model"])
        runner._logger.info(f"[INFO] Loading EMA Checkpoint")
      runner.sample_fid()
  finally:
    tblogger.close()
