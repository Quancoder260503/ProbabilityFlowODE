# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is licensed under a Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# You should have received a copy of the license along with this
# work. If not, see http://creativecommons.org/licenses/by-nc-sa/4.0/
#
# Modified by Minh (2026) : restyled to match Unet.py, removed the torch_utils.persistence
# dependency so the file runs standalone, replaced the custom AttentionOp autograd function
# with plain autograd in FP32, merged the shared preconditioning code into one base class,
# and added load_edm_checkpoint. Parameter and buffer names are unchanged, so state dicts
# of the official EDM checkpoints load with strict = True.
# Original source : networks.py in https://github.com/NVlabs/edm
# This modified file is distributed under the same CC BY-NC-SA 4.0 license (non-commercial use only).

import math
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

'''
=====================================
Networks and preconditioning from EDM

  [1] T. Karras, M. Aittala, T. Aila, S. Laine.
      Elucidating the Design Space of Diffusion-Based Generative Models. NeurIPS 2022.
      https://arxiv.org/abs/2206.00364 , code : https://github.com/NVlabs/edm

  Architectures reimplemented in [1] :
  [2] Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole.
      Score-Based Generative Modeling through Stochastic Differential Equations. ICLR 2021.
      https://arxiv.org/abs/2011.13456 (DDPM++ / NCSN++ -> SongUNet, VP / VE preconditioning)
  [3] P. Dhariwal, A. Nichol. Diffusion Models Beat GANs on Image Synthesis. NeurIPS 2021.
      https://arxiv.org/abs/2105.05233 (ADM -> DhariwalUNet)
  [4] A. Nichol, P. Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML 2021.
      https://arxiv.org/abs/2102.09672 (iDDPM preconditioning)

  BibTeX for [1] :
  @inproceedings{Karras2022edm,
    author = {Tero Karras and Miika Aittala and Timo Aila and Samuli Laine},
    title = {Elucidating the Design Space of Diffusion-Based Generative Models},
    booktitle = {Proc. NeurIPS},
    year = {2022}
  }
=====================================
'''


'''
=====================================
Layers
=====================================
'''


def weight_init(shape, mode, fan_in, fan_out):
  """
  Unified initialisation of weights and biases.
  :param shape : shape of the returned tensor
  :param mode : one of xavier_uniform, xavier_normal, kaiming_uniform, kaiming_normal
  :param fan_in, fan_out : fan in / fan out of the layer
  :return : tensor of the given shape
  """
  if mode == 'xavier_uniform':
    return math.sqrt(6 / (fan_in + fan_out)) * (torch.rand(*shape) * 2 - 1)
  elif mode == 'xavier_normal':
    return math.sqrt(2 / (fan_in + fan_out)) * torch.randn(*shape)
  elif mode == 'kaiming_uniform':
    return math.sqrt(3 / fan_in) * (torch.rand(*shape) * 2 - 1)
  elif mode == 'kaiming_normal':
    return math.sqrt(1 / fan_in) * torch.randn(*shape)
  raise ValueError(f'Invalid init mode "{mode}"')


class Linear(nn.Module):
  def __init__(self,
    in_features,
    out_features,
    bias = True,
    init_mode = 'kaiming_normal',
    init_weight = 1,
    init_bias = 0,
  ):
    super(Linear, self).__init__()
    self.in_features = in_features
    self.out_features = out_features

    init_kwargs = dict(mode = init_mode, fan_in = in_features, fan_out = out_features)
    self.weight = nn.Parameter(weight_init([out_features, in_features], **init_kwargs) * init_weight)
    self.bias = nn.Parameter(weight_init([out_features], **init_kwargs) * init_bias) if bias else None

  def forward(self, inp):
    out = inp @ self.weight.to(inp.dtype).t()
    if self.bias is not None:
      out = out + self.bias.to(inp.dtype)
    return out


class Conv2d(nn.Module):
  # Convolution with optional up / downsampling by a separable FIR filter.
  # kernel = 0 gives a pure resampling layer without weights.
  def __init__(self,
    in_channels,
    out_channels,
    kernel,
    bias = True,
    up = False,
    down = False,
    resample_filter = [1, 1],
    fused_resample = False,
    init_mode = 'kaiming_normal',
    init_weight = 1,
    init_bias = 0,
  ):
    super(Conv2d, self).__init__()
    assert not (up and down), "Conv2d can not both upsample and downsample"
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.up = up
    self.down = down
    self.fused_resample = fused_resample

    init_kwargs = dict(mode = init_mode, fan_in = in_channels * kernel * kernel, fan_out = out_channels * kernel * kernel)
    self.weight = nn.Parameter(weight_init([out_channels, in_channels, kernel, kernel], **init_kwargs) * init_weight) if kernel else None
    self.bias = nn.Parameter(weight_init([out_channels], **init_kwargs) * init_bias) if kernel and bias else None

    fir = torch.as_tensor(resample_filter, dtype = torch.float32)
    fir = torch.outer(fir, fir)[None, None] / fir.sum().square() # (1, 1, k, k), sums to 1
    self.register_buffer('resample_filter', fir if up or down else None)

  def forward(self, inp):
    weight = self.weight.to(inp.dtype) if self.weight is not None else None
    bias = self.bias.to(inp.dtype) if self.bias is not None else None
    fir = self.resample_filter.to(inp.dtype) if self.resample_filter is not None else None
    w_pad = weight.shape[-1] // 2 if weight is not None else 0
    f_pad = (fir.shape[-1] - 1) // 2 if fir is not None else 0

    if self.fused_resample and self.up and weight is not None:
      inp = F.conv_transpose2d(inp, fir.mul(4).tile([self.in_channels, 1, 1, 1]), groups = self.in_channels, \
        stride = 2, padding = max(f_pad - w_pad, 0))
      inp = F.conv2d(inp, weight, padding = max(w_pad - f_pad, 0))
    elif self.fused_resample and self.down and weight is not None:
      inp = F.conv2d(inp, weight, padding = w_pad + f_pad)
      inp = F.conv2d(inp, fir.tile([self.out_channels, 1, 1, 1]), groups = self.out_channels, stride = 2)
    else:
      if self.up:
        inp = F.conv_transpose2d(inp, fir.mul(4).tile([self.in_channels, 1, 1, 1]), groups = self.in_channels, \
          stride = 2, padding = f_pad)
      if self.down:
        inp = F.conv2d(inp, fir.tile([self.in_channels, 1, 1, 1]), groups = self.in_channels, stride = 2, padding = f_pad)
      if weight is not None:
        inp = F.conv2d(inp, weight, padding = w_pad)

    if bias is not None:
      inp = inp + bias.reshape(1, -1, 1, 1)
    return inp


class GroupNorm(nn.Module):
  # Same as nn.GroupNorm, but uses fewer groups when there are less than min_channels_per_group channels per group.
  def __init__(self, num_channels, num_groups = 32, min_channels_per_group = 4, eps = 1e-5):
    super(GroupNorm, self).__init__()
    self.num_groups = min(num_groups, num_channels // min_channels_per_group)
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(num_channels))
    self.bias = nn.Parameter(torch.zeros(num_channels))

  def forward(self, inp):
    return F.group_norm(inp, num_groups = self.num_groups, weight = self.weight.to(inp.dtype), \
      bias = self.bias.to(inp.dtype), eps = self.eps)


def attention_weights(query, key):
  """
  softmax(Q^T K / sqrt(C)) over the spatial positions, computed in FP32 and cast back to the input dtype.
  (The original code uses a custom autograd.Function to save memory in FP16, autograd gives the same values.)
  :param query, key : tensors of shape (batch_size * num_heads, channels_per_head, spatial_dim)
  :return : tensor of shape (batch_size * num_heads, spatial_dim, spatial_dim)
  """
  scale = 1 / math.sqrt(key.shape[1])
  logits = torch.einsum('ncq,nck->nqk', query.float(), key.float() * scale)
  return logits.softmax(dim = 2).to(query.dtype)


'''
=====================================
Unet blocks and embeddings
=====================================
'''


class UNetBlock(nn.Module):
  # Residual block with optional up / downsampling and self attention.
  # Covers everything used by DDPM++, NCSN++ [2] and ADM [3].
  def __init__(self,
    in_channels,
    out_channels,
    emb_channels,
    up = False,
    down = False,
    attention = False,
    num_heads = None,
    channels_per_head = 64,
    dropout = 0,
    skip_scale = 1,
    eps = 1e-5,
    resample_filter = [1, 1],
    resample_proj = False,
    adaptive_scale = True,
    init = dict(),
    init_zero = dict(init_weight = 0),
    init_attn = None,
  ):
    super(UNetBlock, self).__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.emb_channels = emb_channels
    self.dropout = dropout
    self.skip_scale = skip_scale
    self.adaptive_scale = adaptive_scale
    if not attention:
      self.num_heads = 0
    else:
      self.num_heads = num_heads if num_heads is not None else out_channels // channels_per_head

    self.norm0 = GroupNorm(num_channels = in_channels, eps = eps)
    self.conv0 = Conv2d(in_channels = in_channels, out_channels = out_channels, kernel = 3, up = up, down = down, \
      resample_filter = resample_filter, **init)
    self.affine = Linear(in_features = emb_channels, out_features = out_channels * (2 if adaptive_scale else 1), **init)
    self.norm1 = GroupNorm(num_channels = out_channels, eps = eps)
    self.conv1 = Conv2d(in_channels = out_channels, out_channels = out_channels, kernel = 3, **init_zero)

    self.skip = None
    if out_channels != in_channels or up or down:
      kernel = 1 if resample_proj or out_channels != in_channels else 0
      self.skip = Conv2d(in_channels = in_channels, out_channels = out_channels, kernel = kernel, up = up, down = down, \
        resample_filter = resample_filter, **init)

    if self.num_heads:
      self.norm2 = GroupNorm(num_channels = out_channels, eps = eps)
      self.qkv = Conv2d(in_channels = out_channels, out_channels = out_channels * 3, kernel = 1, \
        **(init_attn if init_attn is not None else init))
      self.proj = Conv2d(in_channels = out_channels, out_channels = out_channels, kernel = 1, **init_zero)

  def forward(self, inp, emb):
    """
    :param inp : tensor of shape (B, in_channels, H, W)
    :param emb : embedding of the noise level (and labels), tensor of shape (B, emb_channels)
    :return : tensor of shape (B, out_channels, H', W')
    """
    residual = inp
    out = self.conv0(F.silu(self.norm0(inp)))

    params = self.affine(emb)[:, :, None, None].to(out.dtype) # (B, C or 2C, 1, 1)
    if self.adaptive_scale:
      scale, shift = params.chunk(2, dim = 1)
      out = F.silu(torch.addcmul(shift, self.norm1(out), scale + 1)) # norm(x) * (1 + scale) + shift
    else:
      out = F.silu(self.norm1(out + params))

    out = self.conv1(F.dropout(out, p = self.dropout, training = self.training))
    out = out + (self.skip(residual) if self.skip is not None else residual)
    out = out * self.skip_scale

    if self.num_heads:
      b, c, h, w = out.shape
      qkv = self.qkv(self.norm2(out)).reshape(b * self.num_heads, c // self.num_heads, 3, -1)
      query, key, value = qkv.unbind(2)                             # (B * heads, C / heads, H * W) each
      attn = attention_weights(query, key)                          # (B * heads, H * W, H * W)
      attn_out = torch.einsum('nqk,nck->ncq', attn, value)          # (B * heads, C / heads, H * W)
      out = self.proj(attn_out.reshape(b, c, h, w)) + out
      out = out * self.skip_scale
    return out


class PositionalEmbedding(nn.Module):
  # Sinusoidal noise level embedding, used by DDPM++ and ADM.
  def __init__(self, num_channels, max_positions = 10000, endpoint = False):
    super(PositionalEmbedding, self).__init__()
    self.num_channels = num_channels
    self.max_positions = max_positions
    self.endpoint = endpoint

  def forward(self, noise_labels):
    """
    :param noise_labels : tensor of shape (B,)
    :return : tensor of shape (B, num_channels), laid out as [cos, sin]
    """
    half = self.num_channels // 2
    freqs = torch.arange(start = 0, end = half, dtype = torch.float32, device = noise_labels.device)
    freqs = freqs / (half - (1 if self.endpoint else 0))
    freqs = (1 / self.max_positions) ** freqs
    args = torch.outer(noise_labels, freqs.to(noise_labels.dtype))
    return torch.cat([args.cos(), args.sin()], dim = 1)


class FourierEmbedding(nn.Module):
  # Random Fourier features of the noise level, used by NCSN++.
  def __init__(self, num_channels, scale = 16):
    super(FourierEmbedding, self).__init__()
    self.register_buffer('freqs', torch.randn(num_channels // 2) * scale)

  def forward(self, noise_labels):
    args = torch.outer(noise_labels, (2 * np.pi * self.freqs).to(noise_labels.dtype))
    return torch.cat([args.cos(), args.sin()], dim = 1)


'''
=====================================
Unets
=====================================
'''


class SongUNet(nn.Module):
  # DDPM++ and NCSN++ from [2], equivalent to https://github.com/yang-song/score_sde_pytorch
  def __init__(self,
    img_resolution, # Image resolution at input / output
    in_channels, # Number of color channels at input
    out_channels, # Number of color channels at output
    label_dim = 0, # Number of class labels, 0 = unconditional
    augment_dim = 0, # Augmentation label dimensionality, 0 = no augmentation

    model_channels = 128, # Base multiplier for the number of channels
    channel_mult = [1, 2, 2, 2], # Per-resolution multipliers for the number of channels
    channel_mult_emb = 4, # Multiplier for the dimensionality of the embedding vector
    num_blocks = 4, # Number of residual blocks per resolution
    attn_resolutions = [16], # List of resolutions with self attention
    dropout = 0.10, # Dropout probability of intermediate activations
    label_dropout = 0, # Dropout probability of class labels for classifier-free guidance

    embedding_type = 'positional', # 'positional' for DDPM++, 'fourier' for NCSN++
    channel_mult_noise = 1, # Noise embedding size : 1 for DDPM++, 2 for NCSN++
    encoder_type = 'standard', # 'standard' for DDPM++, 'residual' for NCSN++
    decoder_type = 'standard', # 'standard' for both DDPM++ and NCSN++
    resample_filter = [1, 1], # [1, 1] for DDPM++, [1, 3, 3, 1] for NCSN++
  ):
    super(SongUNet, self).__init__()
    assert embedding_type in ['fourier', 'positional']
    assert encoder_type in ['standard', 'skip', 'residual']
    assert decoder_type in ['standard', 'skip']

    self.label_dropout = label_dropout
    emb_channels = model_channels * channel_mult_emb
    noise_channels = model_channels * channel_mult_noise
    init = dict(init_mode = 'xavier_uniform')
    init_zero = dict(init_mode = 'xavier_uniform', init_weight = 1e-5)
    init_attn = dict(init_mode = 'xavier_uniform', init_weight = np.sqrt(0.2))
    block_kwargs = dict(
      emb_channels = emb_channels,
      num_heads = 1,
      dropout = dropout,
      skip_scale = np.sqrt(0.5),
      eps = 1e-6,
      resample_filter = resample_filter,
      resample_proj = True,
      adaptive_scale = False,
      init = init,
      init_zero = init_zero,
      init_attn = init_attn,
    )

    # Mapping network : noise level (+ labels) -> embedding
    if embedding_type == 'positional':
      self.map_noise = PositionalEmbedding(num_channels = noise_channels, endpoint = True)
    else:
      self.map_noise = FourierEmbedding(num_channels = noise_channels)
    self.map_label = Linear(in_features = label_dim, out_features = noise_channels, **init) if label_dim else None
    self.map_augment = Linear(in_features = augment_dim, out_features = noise_channels, bias = False, **init) if augment_dim else None
    self.map_layer0 = Linear(in_features = noise_channels, out_features = emb_channels, **init)
    self.map_layer1 = Linear(in_features = emb_channels, out_features = emb_channels, **init)

    # Encoder. The ModuleDict keys are the parameter names of the official checkpoints, keep them.
    self.enc = nn.ModuleDict()
    cout = in_channels
    caux = in_channels
    for level, mult in enumerate(channel_mult):
      res = img_resolution >> level
      if level == 0:
        cin = cout
        cout = model_channels
        self.enc[f'{res}x{res}_conv'] = Conv2d(in_channels = cin, out_channels = cout, kernel = 3, **init)
      else:
        self.enc[f'{res}x{res}_down'] = UNetBlock(in_channels = cout, out_channels = cout, down = True, **block_kwargs)
        if encoder_type == 'skip':
          self.enc[f'{res}x{res}_aux_down'] = Conv2d(in_channels = caux, out_channels = caux, kernel = 0, down = True, \
            resample_filter = resample_filter)
          self.enc[f'{res}x{res}_aux_skip'] = Conv2d(in_channels = caux, out_channels = cout, kernel = 1, **init)
        if encoder_type == 'residual':
          self.enc[f'{res}x{res}_aux_residual'] = Conv2d(in_channels = caux, out_channels = cout, kernel = 3, down = True, \
            resample_filter = resample_filter, fused_resample = True, **init)
          caux = cout
      for idx in range(num_blocks):
        cin = cout
        cout = model_channels * mult
        attn = res in attn_resolutions
        self.enc[f'{res}x{res}_block{idx}'] = UNetBlock(in_channels = cin, out_channels = cout, attention = attn, **block_kwargs)
    skips = [block.out_channels for name, block in self.enc.items() if 'aux' not in name]

    # Decoder
    self.dec = nn.ModuleDict()
    for level, mult in reversed(list(enumerate(channel_mult))):
      res = img_resolution >> level
      if level == len(channel_mult) - 1:
        self.dec[f'{res}x{res}_in0'] = UNetBlock(in_channels = cout, out_channels = cout, attention = True, **block_kwargs)
        self.dec[f'{res}x{res}_in1'] = UNetBlock(in_channels = cout, out_channels = cout, **block_kwargs)
      else:
        self.dec[f'{res}x{res}_up'] = UNetBlock(in_channels = cout, out_channels = cout, up = True, **block_kwargs)
      for idx in range(num_blocks + 1):
        cin = cout + skips.pop()
        cout = model_channels * mult
        attn = idx == num_blocks and res in attn_resolutions
        self.dec[f'{res}x{res}_block{idx}'] = UNetBlock(in_channels = cin, out_channels = cout, attention = attn, **block_kwargs)
      if decoder_type == 'skip' or level == 0:
        if decoder_type == 'skip' and level < len(channel_mult) - 1:
          self.dec[f'{res}x{res}_aux_up'] = Conv2d(in_channels = out_channels, out_channels = out_channels, kernel = 0, up = True, \
            resample_filter = resample_filter)
        self.dec[f'{res}x{res}_aux_norm'] = GroupNorm(num_channels = cout, eps = 1e-6)
        self.dec[f'{res}x{res}_aux_conv'] = Conv2d(in_channels = cout, out_channels = out_channels, kernel = 3, **init_zero)

  def forward(self, x, noise_labels, class_labels, augment_labels = None):
    """
    :param x : tensor of shape (B, in_channels, H, W)
    :param noise_labels : c_noise, tensor of shape (B,)
    :param class_labels : one hot labels of shape (B, label_dim), or None
    :param augment_labels : tensor of shape (B, augment_dim), or None
    :return : tensor of shape (B, out_channels, H, W)
    """
    # Mapping
    emb = self.map_noise(noise_labels)
    emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape) # swap to [sin, cos] as in [2]
    if self.map_label is not None:
      labels = class_labels
      if self.training and self.label_dropout:
        keep = (torch.rand([x.shape[0], 1], device = x.device) >= self.label_dropout).to(labels.dtype)
        labels = labels * keep
      emb = emb + self.map_label(labels * np.sqrt(self.map_label.in_features))
    if self.map_augment is not None and augment_labels is not None:
      emb = emb + self.map_augment(augment_labels)
    emb = F.silu(self.map_layer0(emb))
    emb = F.silu(self.map_layer1(emb))

    # Encoder
    skips = []
    aux = x
    for name, block in self.enc.items():
      if 'aux_down' in name:
        aux = block(aux)
      elif 'aux_skip' in name:
        x = skips[-1] = x + block(aux)
      elif 'aux_residual' in name:
        x = skips[-1] = aux = (x + block(aux)) / np.sqrt(2)
      else:
        x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
        skips.append(x)

    # Decoder
    aux = None
    tmp = None
    for name, block in self.dec.items():
      if 'aux_up' in name:
        aux = block(aux)
      elif 'aux_norm' in name:
        tmp = block(x)
      elif 'aux_conv' in name:
        tmp = block(F.silu(tmp))
        aux = tmp if aux is None else tmp + aux
      else:
        if x.shape[1] != block.in_channels:
          x = torch.cat([x, skips.pop()], dim = 1)
        x = block(x, emb)
    return aux


class DhariwalUNet(nn.Module):
  # ADM from [3], equivalent to https://github.com/openai/guided-diffusion
  def __init__(self,
    img_resolution, # Image resolution at input / output
    in_channels, # Number of color channels at input
    out_channels, # Number of color channels at output
    label_dim = 0, # Number of class labels, 0 = unconditional
    augment_dim = 0, # Augmentation label dimensionality, 0 = no augmentation

    model_channels = 192, # Base multiplier for the number of channels
    channel_mult = [1, 2, 3, 4], # Per-resolution multipliers for the number of channels
    channel_mult_emb = 4, # Multiplier for the dimensionality of the embedding vector
    num_blocks = 3, # Number of residual blocks per resolution
    attn_resolutions = [32, 16, 8], # List of resolutions with self attention
    dropout = 0.10, # Dropout probability of intermediate activations
    label_dropout = 0, # Dropout probability of class labels for classifier-free guidance
  ):
    super(DhariwalUNet, self).__init__()
    self.label_dropout = label_dropout
    emb_channels = model_channels * channel_mult_emb
    init = dict(init_mode = 'kaiming_uniform', init_weight = np.sqrt(1 / 3), init_bias = np.sqrt(1 / 3))
    init_zero = dict(init_mode = 'kaiming_uniform', init_weight = 0, init_bias = 0)
    block_kwargs = dict(
      emb_channels = emb_channels,
      channels_per_head = 64,
      dropout = dropout,
      init = init,
      init_zero = init_zero,
    )

    # Mapping
    self.map_noise = PositionalEmbedding(num_channels = model_channels)
    self.map_augment = Linear(in_features = augment_dim, out_features = model_channels, bias = False, **init_zero) if augment_dim else None
    self.map_layer0 = Linear(in_features = model_channels, out_features = emb_channels, **init)
    self.map_layer1 = Linear(in_features = emb_channels, out_features = emb_channels, **init)
    self.map_label = Linear(in_features = label_dim, out_features = emb_channels, bias = False, init_mode = 'kaiming_normal', \
      init_weight = np.sqrt(label_dim)) if label_dim else None

    # Encoder
    self.enc = nn.ModuleDict()
    cout = in_channels
    for level, mult in enumerate(channel_mult):
      res = img_resolution >> level
      if level == 0:
        cin = cout
        cout = model_channels * mult
        self.enc[f'{res}x{res}_conv'] = Conv2d(in_channels = cin, out_channels = cout, kernel = 3, **init)
      else:
        self.enc[f'{res}x{res}_down'] = UNetBlock(in_channels = cout, out_channels = cout, down = True, **block_kwargs)
      for idx in range(num_blocks):
        cin = cout
        cout = model_channels * mult
        self.enc[f'{res}x{res}_block{idx}'] = UNetBlock(in_channels = cin, out_channels = cout, \
          attention = res in attn_resolutions, **block_kwargs)
    skips = [block.out_channels for block in self.enc.values()]

    # Decoder
    self.dec = nn.ModuleDict()
    for level, mult in reversed(list(enumerate(channel_mult))):
      res = img_resolution >> level
      if level == len(channel_mult) - 1:
        self.dec[f'{res}x{res}_in0'] = UNetBlock(in_channels = cout, out_channels = cout, attention = True, **block_kwargs)
        self.dec[f'{res}x{res}_in1'] = UNetBlock(in_channels = cout, out_channels = cout, **block_kwargs)
      else:
        self.dec[f'{res}x{res}_up'] = UNetBlock(in_channels = cout, out_channels = cout, up = True, **block_kwargs)
      for idx in range(num_blocks + 1):
        cin = cout + skips.pop()
        cout = model_channels * mult
        self.dec[f'{res}x{res}_block{idx}'] = UNetBlock(in_channels = cin, out_channels = cout, \
          attention = res in attn_resolutions, **block_kwargs)
    self.out_norm = GroupNorm(num_channels = cout)
    self.out_conv = Conv2d(in_channels = cout, out_channels = out_channels, kernel = 3, **init_zero)

  def forward(self, x, noise_labels, class_labels, augment_labels = None):
    # Mapping
    emb = self.map_noise(noise_labels)
    if self.map_augment is not None and augment_labels is not None:
      emb = emb + self.map_augment(augment_labels)
    emb = F.silu(self.map_layer0(emb))
    emb = self.map_layer1(emb)
    if self.map_label is not None:
      labels = class_labels
      if self.training and self.label_dropout:
        keep = (torch.rand([x.shape[0], 1], device = x.device) >= self.label_dropout).to(labels.dtype)
        labels = labels * keep
      emb = emb + self.map_label(labels)
    emb = F.silu(emb)

    # Encoder
    skips = []
    for block in self.enc.values():
      x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
      skips.append(x)

    # Decoder
    for block in self.dec.values():
      if x.shape[1] != block.in_channels:
        x = torch.cat([x, skips.pop()], dim = 1)
      x = block(x, emb)
    return self.out_conv(F.silu(self.out_norm(x)))


MODELS = {
  'SongUNet' : SongUNet,
  'DhariwalUNet' : DhariwalUNet,
}


'''
=====================================
Preconditioning : D(x; sigma) = c_skip * x + c_out * F(c_in * x, c_noise)
=====================================
'''


class Precond(nn.Module):
  # Shared code of the four preconditionings in [1] (Table 1). Subclasses only define get_scalings.
  def __init__(self,
    img_resolution,
    img_channels,
    label_dim = 0,
    use_fp16 = False,
    model_type = 'SongUNet',
    out_channels = None,
    **model_kwargs,
  ):
    super(Precond, self).__init__()
    self.img_resolution = img_resolution
    self.img_channels = img_channels
    self.label_dim = label_dim
    self.use_fp16 = use_fp16
    self.model = MODELS[model_type](
      img_resolution = img_resolution,
      in_channels = img_channels,
      out_channels = out_channels if out_channels is not None else img_channels,
      label_dim = label_dim,
      **model_kwargs,
    )

  def get_scalings(self, sigma):
    """
    :param sigma : tensor of shape (B, 1, 1, 1)
    :return : c_skip, c_out, c_in, c_noise, each broadcastable to (B, 1, 1, 1)
    """
    raise NotImplementedError

  def forward(self, x, sigma, class_labels = None, force_fp32 = False, **model_kwargs):
    """
    :param x : noisy images x = x_0 + sigma * eps, tensor of shape (B, C, H, W)
    :param sigma : noise level, tensor with 1 or B entries
    :param class_labels : one hot labels (B, label_dim), or None
    :return : denoised images D(x; sigma), float32 tensor of shape (B, C, H, W)
    """
    x = x.to(torch.float32)
    sigma = torch.as_tensor(sigma, dtype = torch.float32, device = x.device).reshape(-1, 1, 1, 1)
    if self.label_dim == 0:
      class_labels = None
    elif class_labels is None:
      class_labels = torch.zeros([1, self.label_dim], device = x.device)
    else:
      class_labels = class_labels.to(torch.float32).reshape(-1, self.label_dim)
    use_half = self.use_fp16 and not force_fp32 and x.device.type == 'cuda'
    dtype = torch.float16 if use_half else torch.float32

    c_skip, c_out, c_in, c_noise = self.get_scalings(sigma)
    c_noise = torch.as_tensor(c_noise, dtype = torch.float32, device = x.device).expand(sigma.shape).flatten() # (B,)

    F_x = self.model((c_in * x).to(dtype), c_noise, class_labels = class_labels, **model_kwargs)
    assert F_x.dtype == dtype
    D_x = c_skip * x + c_out * F_x[:, :self.img_channels].to(torch.float32)
    return D_x

  def round_sigma(self, sigma):
    return torch.as_tensor(sigma)


class VPPrecond(Precond):
  # Variance preserving formulation of [2].
  def __init__(self,
    img_resolution,
    img_channels,
    label_dim = 0,
    use_fp16 = False,
    beta_d = 19.9, # Extent of the noise level schedule
    beta_min = 0.1, # Initial slope of the noise level schedule
    M = 1000, # Original number of timesteps in the DDPM formulation
    epsilon_t = 1e-5, # Minimum t used during training
    model_type = 'SongUNet',
    **model_kwargs,
  ):
    super(VPPrecond, self).__init__(img_resolution, img_channels, label_dim, use_fp16, model_type, **model_kwargs)
    self.beta_d = beta_d
    self.beta_min = beta_min
    self.M = M
    self.epsilon_t = epsilon_t
    self.sigma_min = float(self.sigma(epsilon_t))
    self.sigma_max = float(self.sigma(1))

  def get_scalings(self, sigma):
    c_skip = 1
    c_out = -sigma
    c_in = 1 / (sigma ** 2 + 1).sqrt()
    c_noise = (self.M - 1) * self.sigma_inv(sigma)
    return c_skip, c_out, c_in, c_noise

  def sigma(self, t):
    t = torch.as_tensor(t)
    return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()

  def sigma_inv(self, sigma):
    sigma = torch.as_tensor(sigma)
    return ((self.beta_min ** 2 + 2 * self.beta_d * (1 + sigma ** 2).log()).sqrt() - self.beta_min) / self.beta_d


class VEPrecond(Precond):
  # Variance exploding formulation of [2].
  def __init__(self,
    img_resolution,
    img_channels,
    label_dim = 0,
    use_fp16 = False,
    sigma_min = 0.02, # Minimum supported noise level
    sigma_max = 100, # Maximum supported noise level
    model_type = 'SongUNet',
    **model_kwargs,
  ):
    super(VEPrecond, self).__init__(img_resolution, img_channels, label_dim, use_fp16, model_type, **model_kwargs)
    self.sigma_min = sigma_min
    self.sigma_max = sigma_max

  def get_scalings(self, sigma):
    c_skip = 1
    c_out = sigma
    c_in = 1
    c_noise = (0.5 * sigma).log()
    return c_skip, c_out, c_in, c_noise


class iDDPMPrecond(Precond):
  # Improved DDPM formulation of [4]. The network outputs 2 * img_channels (mean and variance), only the first half is used.
  def __init__(self,
    img_resolution,
    img_channels,
    label_dim = 0,
    use_fp16 = False,
    C_1 = 0.001, # Timestep adjustment at low noise levels
    C_2 = 0.008, # Timestep adjustment at high noise levels
    M = 1000, # Original number of timesteps in the DDPM formulation
    model_type = 'DhariwalUNet',
    **model_kwargs,
  ):
    super(iDDPMPrecond, self).__init__(img_resolution, img_channels, label_dim, use_fp16, model_type, \
      out_channels = img_channels * 2, **model_kwargs)
    self.C_1 = C_1
    self.C_2 = C_2
    self.M = M

    # Discrete noise levels u_M = 0 < u_{M-1} < ... < u_0
    u = torch.zeros(M + 1)
    for j in range(M, 0, -1):
      u[j - 1] = ((u[j] ** 2 + 1) / (self.alpha_bar(j - 1) / self.alpha_bar(j)).clip(min = C_1) - 1).sqrt()
    self.register_buffer('u', u)
    self.sigma_min = float(u[M - 1])
    self.sigma_max = float(u[0])

  def get_scalings(self, sigma):
    c_skip = 1
    c_out = -sigma
    c_in = 1 / (sigma ** 2 + 1).sqrt()
    c_noise = self.M - 1 - self.round_sigma(sigma, return_index = True).to(torch.float32)
    return c_skip, c_out, c_in, c_noise

  def alpha_bar(self, j):
    j = torch.as_tensor(j)
    return (0.5 * np.pi * j / self.M / (self.C_2 + 1)).sin() ** 2

  def round_sigma(self, sigma, return_index = False):
    """
    Snap sigma to the nearest discrete noise level u_j.
    :return : u_j (or j if return_index), with the shape of sigma
    """
    sigma = torch.as_tensor(sigma)
    dist = torch.cdist(sigma.to(self.u.device).to(torch.float32).reshape(1, -1, 1), self.u.reshape(1, -1, 1))
    index = dist.argmin(2)
    result = index if return_index else self.u[index.flatten()].to(sigma.dtype)
    return result.reshape(sigma.shape).to(sigma.device)


class EDMPrecond(Precond):
  def __init__(self,
    img_resolution,
    img_channels,
    label_dim = 0,
    use_fp16 = False,
    sigma_min = 0, # Minimum supported noise level
    sigma_max = float('inf'), # Maximum supported noise level
    sigma_data = 0.5, # Expected standard deviation of the training data
    model_type = 'DhariwalUNet',
    **model_kwargs,
  ):
    super(EDMPrecond, self).__init__(img_resolution, img_channels, label_dim, use_fp16, model_type, **model_kwargs)
    self.sigma_min = sigma_min
    self.sigma_max = sigma_max
    self.sigma_data = sigma_data

  def get_scalings(self, sigma):
    c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
    c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
    c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
    c_noise = sigma.log() / 4
    return c_skip, c_out, c_in, c_noise




def load_edm_checkpoint(path, device = 'cpu'):
  if not str(path).endswith('.pkl'):
    raise ValueError(f'Expected an EDM .pkl checkpoint, got "{path}"')
  with open(path, 'rb') as f:
    neural_net = pickle.load(f)['ema']
  return neural_net.to(device)