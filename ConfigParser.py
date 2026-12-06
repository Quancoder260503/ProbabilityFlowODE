import os
import argparse
import yaml


def str2bool(value):
  """
  Parse yes / no style strings into a bool (argparse's type = bool treats any non-empty string as True).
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
  parser = argparse.ArgumentParser()

  ## Experiment
  parser.add_argument("--model_version", type = str, required = True)
  parser.add_argument("--doc", type = str, required = True, help = "name of the run folder for logs and checkpoints")
  parser.add_argument("--config", default = None, type = str, required = False, help = "optional yaml file, its values override the defaults below")
  parser.add_argument("--resume_training", default = False, type = str2bool, required = False)
  parser.add_argument("--device", default = "cuda", type = str, required = False)
  parser.add_argument("--path", default = "", type = str, required = False, help = "project folder (datasets, fid_stats, experiments)")
  parser.add_argument("--model_prefix", default = None, type = str, required = False, help = "run folder, checkpoints go to <model_prefix>/models (default : <path>/experiments/<doc>)")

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

  ## Optimization
  parser.add_argument("--optimizer", default = "AdamW", type = str, required = False, choices = ["AdamW", "Adam", "RMSProp", "SGD"])
  parser.add_argument("--learning_rate", default = 1e-4, type = float, required = False)
  parser.add_argument("--weight_decay", default = 1e-5, type = float, required = False)
  parser.add_argument("--betas", default = [0.9, 0.999], nargs = 2, type = float, required = False, help = "Adam betas, e.g. --betas 0.9 0.999")
  parser.add_argument("--max_grad", default = 1.0, type = float, required = False, help = "gradient clipping norm")
  parser.add_argument("--max_epochs", "--num_training_epochs", dest = "max_epochs", default = 500, type = int, required = False)
  parser.add_argument("--snapshot_saving_steps", default = 10, type = int, required = False, help = "save a checkpoint every N epochs")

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
  parser.add_argument("--model_architecture", default = "unet", type = str, required = False, choices = ["unet"])
  parser.add_argument("--in_channels", default = 3, type = int, required = False, help = "image channels (1 for MNIST, 3 for RGB)")
  parser.add_argument("--model_channels", default = 64, type = int, required = False, help = "base channel count, must be divisible by 32 (GroupNorm)")
  parser.add_argument("--out_channels", default = 3, type = int, required = False, help = "output channels, equal to in_channels")
  parser.add_argument("--num_residual_blocks", default = 1, type = int, required = False)
  parser.add_argument("--attention_resolutions", "--attention_resolution", dest = "attention_resolutions", default = [2, 4, 8], nargs = "+", type = int, required = False, help = "downsampling rates with attention, e.g. --attention_resolutions 2 4 8")
  parser.add_argument("--channel_mult", default = [1, 2, 4, 8], nargs = "+", type = int, required = False, help = "e.g. --channel_mult 1 2 4 8")
  parser.add_argument("--dropout", default = 0.1, type = float, required = False)
  parser.add_argument("--conv_resample", default = True, type = str2bool, required = False)
  parser.add_argument("--dims", default = 2, type = int, required = False)
  parser.add_argument("--num_classes", default = None, type = int, required = False)
  parser.add_argument("--num_attention_heads", default = 8, type = int, required = False)
  parser.add_argument("--use_scale_shift_norm", default = True, type = str2bool, required = False, help = "use AdaGN (scale and shift from the time embedding)")
  parser.add_argument("--residual_block_up_down", default = True, type = str2bool, required = False)
  parser.add_argument("--embedding_to_model_dim_ratio", default = 8, type = int, required = False)

  ## Diffusion
  parser.add_argument("--diffusion_num_timesteps", "--diffusion_num_time_steps", dest = "diffusion_num_timesteps", default = 300, type = int, required = False, help = "number of noising / denoising timesteps")
  parser.add_argument("--noise_scheduler", default = "cosine", type = str, required = False, choices = ["linear", "cosine", "sqrt", "sigmoid"])
  parser.add_argument("--timesteps_sampling", default = "antithetic_sampling", type = str, required = False, choices = ["antithetic_sampling", "uniform_time_sampling"])
  parser.add_argument("--obj", default = "eps", type = str, required = False, choices = ["eps", "score_fn"], help = "network output : the noise, or sigma_t^2 * score")
  parser.add_argument("--num_samples", default = 1, type = int, required = False, help = "k for the best-of-k training loss (1 = standard loss)")

  ## Sampling
  parser.add_argument("--sampler", default = "ddpm", type = str, required = False, choices = ["ddpm", "ddim"])
  parser.add_argument("--num_sampling_steps", default = 50, type = int, required = False, help = "number of DDIM steps (DDPM always uses all timesteps)")
  parser.add_argument("--cfg_scale", default = 1.0, type = float, required = False, help = "classifier-free guidance weight, 1.0 = no guidance")
  parser.add_argument("--clipped_denoiser", default = True, type = str2bool, required = False, help = "clip the predicted x_0 to [-1, 1] while sampling")
  parser.add_argument("--num_fid_samples", default = 10, type = int, required = False, help = "number of images generated by sample_fid")
  parser.add_argument("--sampling_batch_size", default = 5, type = int, required = False)
  parser.add_argument("--image_folder", default = "gen_image", type = str, required = False)
  parser.add_argument("--save_gif", default = True, type = str2bool, required = False, help = "save the denoising process of the inpainting grids as gifs")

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

  ## Evaluation
  parser.add_argument("--metrics", default = ["fid", "kid", "is", "precision_recall", "density_coverage"], nargs = "+", type = str, required = False,
                      choices = ["fid", "kid", "is", "precision_recall", "density_coverage"])
  parser.add_argument("--num_fid_real_samples", default = 50000, type = int, required = False, help = "number of real images for the reference statistics")

  return parser


def parse_args(argv = None):
  """
  Parse the command line. If --config is given, its yaml values replace the defaults,
  and anything typed on the command line still wins.
  :param argv : list of strings, None = sys.argv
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
  assert args.out_channels == args.in_channels, "out_channels must equal in_channels (the network predicts the noise)"
  return args


def get_params(args):
  """
  :return : the dict of settings used by ProbabilisticRunner, i.e. ProbabilisticRunner(get_params(args), logger, tblogger)
  """
  return vars(args).copy()