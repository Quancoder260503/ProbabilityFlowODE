import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
import imageio_ffmpeg
import matplotlib as mpl
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from PIL import Image, ImageSequence

mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

def to_numpy(x):
  """Turn a torch tensor, list or array into a float numpy array."""
  if hasattr(x, "detach"):
    x = x.detach().cpu().numpy()
  return np.asarray(x, dtype=float)


def plot_points(
  points, 
  title = "", 
  source_points = None, 
  lim = None, 
  save_path = None
):
  """ 
  Scatter plot of 2D points.
  Args:
   - points : (N, 2) array or tensor
   - title : plot title
   - source_points : optional (M, 2) points drawn faintly behind, e.g. the training data
   - lim : the axes go from -lim to lim; worked out from the points if None
   - save_path : optional file to save the figure to
  """
  points = to_numpy(points)

  fig, ax = plt.subplots(figsize = (6, 6))
  if source_points is not None:
    source_points = to_numpy(source_points)
    ax.scatter(source_points[:, 0], source_points[:, 1], s = 6, color = "lightgray", alpha = 0.5, label = "data")
  ax.scatter(points[:, 0], points[:, 1], s = 6, color = "tab:orange", alpha = 0.8, label = "samples")

  if lim is None:
    lim = np.abs(points).max() + 0.3
  ax.set_xlim(-lim, lim)
  ax.set_ylim(-lim, lim)
  ax.set_aspect("equal")
  ax.set_title(title)
  if source_points is not None:
    ax.legend(loc = "upper right", frameon = False)
  if save_path is not None:
    fig.savefig(save_path, dpi = 120, bbox_inches = "tight")
  plt.show()


def noised_density_and_score(x, data, scale, sigma):
  """  
 Density and score of the data after adding Gaussian noise:
    p(x) = 1/N * sum_i Normal(x | scale * data_i, sigma ^ 2 * I)
  For a diffusion model, scale = sqrt(alpha_bar_t) and sigma = sqrt(1 - alpha_bar_t).
  Args: 
   - x:  (M, 2) points to evaluate at
   - data: (N, 2) clean data
   Returns the density, shape (M,), and the score (gradient of log p), shape (M, 2).
  """
  diff = x[:, None, :] - scale * data[None, :, :]  # (M, N, 2), the difference is ~N(0, sigma ^ 2 * I)  
  log_kernel = -0.5 * (diff ** 2).sum(-1) / sigma ** 2  # (M, N), estimation of the log density 

  # Subtract the max before exp() so nothing underflows to zero.
  log_kernel_max = log_kernel.max(axis = 1, keepdims = True) #(M, ) 
  weights = np.exp(log_kernel - log_kernel_max) # Normalization, #(M, N)
  weights_sum = weights.sum(axis = 1, keepdims = True) #(M, )

  log_density = (log_kernel_max + np.log(weights_sum))[:, 0] #(M, )
  log_density -= np.log(len(data)) + np.log(2 * np.pi * sigma ** 2) # scalar in fact 

  score = -(weights[..., None] * diff).sum(1) / weights_sum / sigma ** 2 # score is estimated as mean trajectory of the conditional distribution. 
  return np.exp(log_density), score


def match_length(values, num_frames):
  """
  Stretch a list of per-step values to num_frames entries by linear interpolation.
  Useful when a sampler returns one more frame (the starting noise) than time steps.
  """
  values = to_numpy(values)
  if len(values) == num_frames:
    return values
  return np.interp(np.linspace(0, 1, num_frames), np.linspace(0, 1, len(values)), values)


def visualizing_score_field_flow(
  trajectories,
  time_steps,
  score_fn,
  gaussian_diffusion,
  data,
  output,
  num_samples,
  grid_n,
  fps,
  duration,
  trail = 10,
  hold = 1.0,
  save_gif = False,
  xlim = (-8.5, 8.5),
  ylim = (-8.5, 8.5),
  pace = "motion",
  label = None,
):
  """
  Animate a diffusion sampler (e.g. DDIM or the probability flow ODE) over the score field.

  trajectories : (T, N, 2) sample positions at each step of the sampler
  time_steps : (T,) diffusion time step of each frame
  score_fn : function (x of shape (M, 2), t: int) -> score of shape (M, 2)
  gaussian_diffusion : object with sqrt_alphas_cumprod and sqrt_one_minus_alphas_cumprod
  data : (N, 2) clean training data, used to draw the density
  output : output file name, saved as gif/{name}_field.mp4
  The other arguments are described in render_field_animation.
  """
  num_frames = len(trajectories)
  time_steps = np.round(match_length(time_steps, num_frames)).astype(int)
  scales = to_numpy(gaussian_diffusion.sqrt_alphas_cumprod)[time_steps]
  sigmas = to_numpy(gaussian_diffusion.sqrt_one_minus_alphas_cumprod)[time_steps]

  def field_fn(k, points):
    # The raw score blows up as t -> 0, so draw sigma * score instead.
    # It points the same way and stays a similar size at every t.
    return sigmas[k] * to_numpy(score_fn(points, int(time_steps[k])))

  def caption_fn(k):
    return f"t = {time_steps[k]}, σ = {sigmas[k]:.3f}"

  return render_field_animation(
    trajectories, 
    data, 
    output, 
    scales, 
    sigmas, 
    field_fn, 
    caption_fn,
    num_samples = num_samples, 
    grid_n = grid_n, 
    fps = fps, 
    duration = duration,
    trail = trail, 
    hold = hold, 
    save_gif = save_gif, 
    xlim = xlim, 
    ylim = ylim,
    pace = pace, 
    label = label,
  )


def visualizing_flow_matching(
  trajectories,
  time_steps,
  velocity_fn,
  data,
  name,
  num_samples,
  grid_n,
  fps,
  duration,
  trail = 10,
  hold = 1.0,
  save_gif = False,
  xlim = (-8.5, 8.5),
  ylim = (-8.5, 8.5),
  pace = "motion",
  label = None,
):
  """
   Animate a flow matching model with straight paths x_t = f(t) * noise + g(t) * data,
   going from t = 0 (pure noise) to t = 1 (data).

   trajectories : (T, N, 2) sample positions from the ODE solver; the first frame is the noise
   time_steps : (T,) the t value (0 to 1) of each frame
   velocity_fn:  function (x of shape (M, 2), t: float) -> velocity of shape (M, 2)
   data:         (N, 2) clean training data, used to draw the density
   name:         output file name, saved as gif/{name}_field.mp4
   The other arguments are described in render_field_animation.
  """
  time_steps = match_length(time_steps, len(trajectories))

    # At time t the samples follow 1/N * sum_i Normal(x | t * data_i, (1 - t)^2 * I).
  scales = time_steps
  sigmas = 1.0 - time_steps

  def field_fn(k, points):
    return to_numpy(velocity_fn(points, float(time_steps[k])))

  def caption_fn(k):
    return f"t = {time_steps[k]:.2f}"

  return render_field_animation(
    trajectories, 
    data, 
    name, 
    scales, 
    sigmas, 
    field_fn, 
    caption_fn,
    num_samples = num_samples, 
    grid_n = grid_n, 
    fps = fps, 
    duration = duration,
    trail = trail, 
    hold = hold, 
    save_gif = save_gif, 
    xlim = xlim, 
    ylim = ylim,
    pace = pace, 
    label = label,
  )


def render_field_animation(
  trajectories,
  data,
  output,
  scales,
  sigmas,
  field_fn,
  caption_fn,
  num_samples,
  grid_n,
  fps,
  duration,
  trail = 10,
  hold = 1.0,
  save_gif = False,
  xlim = (-8.5, 8.5),
  ylim = (-8.5, 8.5),
  pace = "motion",
  label = None,
):
  """
  Draw the density, the vector field and the moving samples, and save the animation. 
  Args: 
    trajectories: (T, N, 2) sample positions at each step
    data : (N, 2) clean data
    output : output file name, saved as gif/{name}_field.mp4
    scales, sigmas: (T,) the density at step k is 1/N * sum_i Normal(x | scales[k] * data_i, sigmas[k]^2 * I)
    field_fn : function (k, points of shape (M, 2)) -> the field at step k, shape (M, 2)
    caption_fn : function (k) -> text shown at the top left at step k
    num_samples:  how many samples to draw
    grid_n: number of arrows along the shorter side of the plot
    fps, duration: frame rate and length in seconds of the moving part
    trail : how many past frames each sample's tail shows (0 for no tail)
    hold : seconds to hold the last frame
    save_gif : also save a .gif next to the .mp4 (a much bigger file)
    xlim, ylim : the region to show, e.g. xlim = (-10, 10), ylim = (-4, 4) for wide data
    pace: "motion" gives more screen time to steps where the samples move a lot, "steps" gives every step the same time
    label : text shown at the top right, defaults to name
    Returns the path of the saved .mp4.
  """
  trajectories = to_numpy(trajectories)
  data = to_numpy(data)
  num_steps = len(trajectories)

  # Draw only a random subset of the samples, and use at most 700 data points for the density.
  keep = np.random.choice(trajectories.shape[1], min(num_samples, trajectories.shape[1]), replace = False)
  trajectories = trajectories[:, keep]
  data = data[np.random.choice(len(data), min(700, len(data)), replace = False)]

  (x_min, x_max), (y_min, y_max) = xlim, ylim
  width, height = x_max - x_min, y_max - y_min

    # A fine grid for the density image and a coarse grid for the arrows.
  pixels = 160
  density_x, density_y = np.meshgrid(
    np.linspace(x_min, x_max, int(pixels * width / min(width, height))),
    np.linspace(y_min, y_max, int(pixels * height / min(width, height))),
  )
  density_points = np.column_stack([density_x.ravel(), density_y.ravel()])

  spacing = min(width, height) / grid_n
  arrow_x, arrow_y = np.meshgrid(
    np.arange(x_min + spacing / 2, x_max, spacing),
    np.arange(y_min + spacing / 2, y_max, spacing),
  )
  arrow_points = np.column_stack([arrow_x.ravel(), arrow_y.ravel()])

  # Work out the density and the arrows for every step up front.
  densities, arrows = [], []
  for k in range(num_steps):
    # Keep a little noise in the picture so the density stays smooth near the data.
    sigma = max(sigmas[k], 0.08)
    density, _ = noised_density_and_score(density_points, data, scales[k], sigma)
    densities.append(density.reshape(density_x.shape))

    # Arrow length grows with the field's strength, capped at 90% of the grid spacing.
    field = to_numpy(field_fn(k, arrow_points))
    strength = np.linalg.norm(field, axis=1, keepdims=True)
    length = 0.9 * spacing * np.minimum(strength / (np.percentile(strength, 90) + 1e-8), 1.0)
    arrows.append(field / (strength + 1e-8) * length)

    # How far along the sampler we are at each animation frame.
    if pace == "motion":
      # Each step gets screen time in proportion to how far the samples move in it,
      # plus a small fixed share, so the interesting part is shown slowly.
      moved = np.linalg.norm(np.diff(trajectories, axis=0), axis=-1).mean(axis=1)
      share = 0.8 * moved / moved.sum() + 0.2 / (num_steps - 1)
      progress_at_step = np.concatenate([[0.0], np.cumsum(share)])
      progress_at_step /= progress_at_step[-1]
    else:
      progress_at_step = np.linspace(0, 1, num_steps)

  moving_frames = int(fps * duration)
  total_frames = moving_frames + int(fps * hold)

  def step_at_frame(frame):
    """Fractional sampler step shown at an animation frame, eased in and out."""
    progress = np.clip(frame / max(moving_frames - 1, 1), 0.0, 1.0)
    progress = 0.5 - 0.5 * np.cos(np.pi * progress)
    return np.interp(progress, progress_at_step, np.arange(num_steps))

  def positions_at(step):
    """Sample positions at a fractional step, blending the two nearest steps."""
    lower = min(int(step), num_steps - 1)
    upper = min(lower + 1, num_steps - 1)
    frac = step - lower
    return (1 - frac) * trajectories[lower] + frac * trajectories[upper]

  # Figure: the plot fills the whole canvas, captions sit inside the top edge.
  fig_width = 7.0
  fig = plt.figure(figsize = (fig_width, fig_width * height / width))
  ax = fig.add_axes([0, 0, 1, 1])
  ax.set_xlim(x_min, x_max)
  ax.set_ylim(y_min, y_max)
  ax.set_aspect("equal")
  ax.axis("off")

  density_image = ax.imshow(
    densities[0], 
    extent = (x_min, x_max, y_min, y_max), 
    origin = "lower",
    cmap = "Blues", 
    interpolation = "bicubic", 
    zorder = 0,
  )
  quiver = ax.quiver(
    arrow_x.ravel(), 
    arrow_y.ravel(), 
    arrows[0][:, 0],
    arrows[0][:, 1],
    angles = "xy", 
    scale_units = "xy", 
    scale = 1, 
    color = "#333", 
    alpha = 0.75,
    width = 0.0025, 
    headwidth = 4, 
    headlength = 4, 
    headaxislength = 3.5, 
    zorder = 2,
  )
  tails = LineCollection([], linewidths = 1.0, capstyle = "round", zorder = 3)
  ax.add_collection(tails)
  dots = ax.scatter([], [], s = 10, color = "tab:orange", edgecolors = "white", linewidths = 0.3, zorder = 4)
  pad = 0.02
  caption_style = dict(
    transform = ax.transAxes, 
    va = "top", 
    color = "#444", 
    fontsize = 11, 
    zorder = 5,
    bbox = dict(
      boxstyle = "round,pad=0.3", 
      facecolor = "white", 
      edgecolor = "none", 
      alpha = 0.85
    )
  )

  caption_left = ax.text(pad, 1 - pad, "", ha = "left", **caption_style)
  ax.text(1 - pad, 1 - pad, label or output, ha = "right", **caption_style)

  def update(frame):
    step = step_at_frame(frame)
    k = int(round(step))

    density_image.set_data(densities[k])
    density_image.set_clim(0, densities[k].max())
    quiver.set_UVC(arrows[k][:, 0], arrows[k][:, 1])

    # Tails: where each sample was over the last few frames, fading out towards the end.
    history = np.stack([positions_at(step_at_frame(frame - j)) for j in range(trail, -1, -1)], axis = 1)
    if trail > 0:
      segments = np.stack([history[:, :-1], history[:, 1:]], axis = 2).reshape(-1, 2, 2)
      colours = np.tile(to_rgba("tab:orange"), (len(segments), 1))
      colours[:, 3] = np.tile(np.linspace(0.0, 0.5, trail), len(history))
      tails.set_segments(segments)
      tails.set_color(colours)

    dots.set_offsets(history[:, -1])
    caption_left.set_text(caption_fn(k))
    return []

  anim = animation.FuncAnimation(fig, update, frames = total_frames, interval = 1000 / fps)
  os.makedirs("gif", exist_ok = True)
  out = f"gif/{output}_field"
  writer = animation.FFMpegWriter(
    fps = fps,
    codec = "libx264",
    extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart"],
  )
  
  anim.save(out + ".mp4", writer = writer, dpi = 140)
  if save_gif: 
    anim.save(out + ".gif", writer = "pillow", fps = fps, dpi = 100)
  plt.close(fig)
  return out + ".mp4"



def animate_toy_trajectories(
  trajectories, 
  sigmas, 
  data, 
  output_path, 
  num_paths = 300, 
  dim = 0,
  fps = 30, 
  duration = 7, 
  hold_seconds = 2, 
  trail = 8
):
  num_steps, num_samples, _ = trajectories.shape
  path_idx = np.random.choice(num_samples, min(num_paths, num_samples), replace = False)
  frame_steps = np.linspace(0, num_steps - 1, fps * duration).round().astype(int)
  frame_steps = np.concatenate([frame_steps, np.full(fps * hold_seconds, num_steps - 1)])  

  fig, (ax_space, ax_sigma) = plt.subplots(1, 2, figsize = (13, 6))


  lim = np.abs(trajectories[-1]).max() * 1.3
  ax_space.set_xlim(-lim, lim)
  ax_space.set_ylim(-lim, lim)
  ax_space.set_aspect("equal")
  ax_space.scatter(data[:, 0], data[:, 1], s = 2, c = "k", alpha = 0.15)
  trails = LineCollection([], colors = "tab:orange", linewidths = 0.6, alpha = 0.5)
  ax_space.add_collection(trails)
  points = ax_space.scatter([], [], s = 5, c = "r")
  title = ax_space.set_title("")


  y_grid = np.linspace(trajectories[..., dim].min(), trajectories[..., dim].max(), 300)
  density = np.stack([
    np.exp(-(y_grid[:, None] - data[None, :, dim]) ** 2 / (2 * sigma ** 2)).mean(1) / sigma
    for sigma in sigmas
  ], axis = 1)
  density = density / density.max(0, keepdims = True)
  ax_sigma.pcolormesh(sigmas, y_grid, density, cmap = "Oranges", shading = "auto")
  path_lines = [ax_sigma.plot([], [], linewidth = 0.8, alpha = 0.8)[0] for _ in path_idx[:60]]
  cursor = ax_sigma.axvline(sigmas[0], color = "r", linewidth = 1)
  ax_sigma.set_xscale("log")
  ax_sigma.set_xlim(sigmas[0], sigmas[-1])
  ax_sigma.set_xlabel("sigma")
  ax_sigma.set_ylabel(f"x[{dim}]")
  ax_sigma.set_title("trajectories vs noise level")

  def update(frame):
    k = frame_steps[frame]
    start = max(0, k - trail)
    segments = np.stack([trajectories[start:k, path_idx], trajectories[start + 1:k + 1, path_idx]], axis = 2)
    trails.set_segments(segments.reshape(-1, 2, 2))
    points.set_offsets(trajectories[k, path_idx])
    for line, i in zip(path_lines, path_idx[:60]):
      line.set_data(sigmas[:k + 1], trajectories[:k + 1, i, dim])
    cursor.set_xdata([sigmas[k], sigmas[k]])
    title.set_text(f"sigma = {sigmas[k]:.3f}")
    return [trails, points, cursor, title, *path_lines]

  anim = FuncAnimation(fig, update, frames = len(frame_steps), blit = False)
  anim.save(output_path, writer = PillowWriter(fps = fps))
  fig.savefig(os.path.splitext(output_path)[0] + "_last.png", dpi = 150)
  plt.close(fig)

  gif = Image.open(output_path)
  frames = [frame.copy() for frame in ImageSequence.Iterator(gif)]
  frames[0].save(output_path, save_all = True, append_images = frames[1:], duration = 1000 // fps)