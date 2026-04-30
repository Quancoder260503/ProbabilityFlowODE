# Reimplemented for educational purpose from OpenAI's diffusion repos
#     GLIDE: https://github.com/openai/glide-text2im/blob/main/glide_text2im/gaussian_diffusion.py
#     ADM:   https://github.com/openai/guided-diffusion/blob/main/guided_diffusion
#     IDDPM: https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py

from abc import ABC, abstractmethod
import numpy as np 
import torch 


def schedule_sampler_factory(name, diffusion): 
    """
    Create a Schedule Sampler from a library of pre-defined samplers. 
    :param name : the name of the sampler 
    :param diffusion : the diffusion object to sample for 
    """

    if name == 'uniform':
        return UniformSampler( )
    

class ScheduleSampler(ABC):
    """
    A distribution over timesteps in the diffusion process, intended to reduce
    the variance of the objective. By default, samplers perform unbiased importance
    sampling, in which the objective's mean is unchanged. However, subclasses may override
    sample() to change how the resampled terms are reweighted, allowing for actual 
    changes in the objective. 
    """

    @abstractmethod
    def weights(self): 
        """
        Get a numpy array of weights, one per diffusion step. 
        The weights need not to be normalized, but must be positive 
        """
    
    def sample(self, batch_size, device):
        """
        Importance-sample timesteps for a batch.
        :param batch_size: the number of timesteps to sample.
        :param device: the torch device to save to.
        :return: a tuple (timesteps, weights):
                 - timesteps: a tensor of timestep indices.
                 - weights: a tensor of weights to scale the resulting losses.
        """
        w = self.weights()
        p = w / np.sum(w)
        indices_np = np.random.choice(len(p), size = (batch_size, ), p = p)
        indices = torch.from_numpy(indices_np).long().to(device) 
        weights_np = 1 / (len(p) * p[indices_np])
        weights = torch.from_numpy(weights_np).long().to(device)
        return indices, weights 

class UniformSampler(ScheduleSampler): 
    def __init__(self, diffusion): 
        self.diffusion = diffusion 
        self.weights_  = np.ones([diffusion.num_timesteps])

    def weights(self):
        return self.weights_ 
