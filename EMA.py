import copy
import torch
import torch.nn as nn


def unwrap(module):
  """
  Return the underlying model of a DataParallel / DistributedDataParallel wrapper (both store it in .module).
  """
  return module.module if isinstance(module, (nn.DataParallel, nn.parallel.DistributedDataParallel)) else module


class EMAHelper(object):
  """
  Exponential moving average of the model parameters :
    shadow <- mu * shadow + (1 - mu) * param
  """
  def __init__(self, mu = 0.999):
    self.mu = mu
    self.shadow = {}
    self.step = 0 # number of update_ema calls, for the warm-up

  def register(self, module):
    for name, param in unwrap(module).named_parameters():
      if param.requires_grad:
        self.shadow[name] = param.data.clone()

  @torch.no_grad()
  def update(self, module):
    for name, param in unwrap(module).named_parameters():
      if param.requires_grad:
        ## shadow = mu * shadow + (1 - mu) * param, in place (no new tensor every step)
        self.shadow[name].mul_(self.mu).add_(param.data, alpha = 1.0 - self.mu)

  @torch.no_grad()
  def ema(self, module):
    """
    Copy the EMA weights into the module (overwrites its current weights).
    """
    for name, param in unwrap(module).named_parameters():
      if param.requires_grad:
        param.data.copy_(self.shadow[name].data)

  @torch.no_grad()
  def update_ema(self, ema_model, model, step_start_ema = 0):
    """
    Update a separate EMA model in place (used by ProbabilisticRunner, which keeps its own frozen copy).
    For the first step_start_ema steps the EMA model just copies the weights : early weights are poor, averaging them only slows training down.
    """
    self.step += 1
    model = unwrap(model)
    if self.step < step_start_ema:
      ema_model.load_state_dict(model.state_dict())
      return
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
      ## ema = mu * ema + (1 - mu) * param
      ema_param.mul_(self.mu).add_(param.data, alpha = 1.0 - self.mu)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()): # e.g. norm statistics are copied, not averaged
      ema_buffer.copy_(buffer)

  def ema_copy(self, module):
    """
    Return a copy of the module with the EMA weights, the original module is left unchanged.
    """
    module_copy = copy.deepcopy(module) # works for any model, no config object needed
    self.ema(module_copy)
    return module_copy

  def state_dict(self):
    return self.shadow

  def load_state_dict(self, state_dict):
    self.shadow = state_dict