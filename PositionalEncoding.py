"""
Reimplemented from 
https://github.com/idiap/potr/blob/1e194130cd012d3c9a6137052f402e6f7fb5b71b/utils/PositionEncodings.py#L109
"""

import math 
import numpy as np 
import matplotlib.pyplot as plt
import torch.nn as nn 
import torch 
import torch.nn.functional as F 
import cv2 
 

class PositionalEncoding1D(object):
    """
    Positional Encoding for 1D sequences 
    """
    def __init__(self, position_dim = 512, temperature = 10000, alpha = 1):
        self.position_dim = position_dim 
        self.temperature  = temperature 
        self.alpha        = alpha 
    
    def get_angles(self, position, index): 
        angle_rates = 1.0 / np.power(self.temperature, (2 * (index // 2)) / np.float32(self.position_dim))
        return self.alpha * position * angle_rates
    
    def __call__(self, sequence_length):
        angle_radians = self.get_angles(
            np.arange(sequence_length)[:, np.newaxis], 
            np.arange(self.position_dim)[np.newaxis, :]
        ) # (sequence_length, position_dim)

        angle_radians[:, 0::2] = np.sin(angle_radians[:, 0::2])
        angle_radians[:, 1::2] = np.cos(angle_radians[:, 1::2])
        
        position_encoding = angle_radians[np.newaxis, ...] # (1, sequence_length, pos_dim) 
        position_encoding = position_encoding.astype(np.float32)

        return torch.from_numpy(position_encoding)
    
    @staticmethod
    def visualize_1d_encoding(num_visualized):
        position_encoder = PositionalEncoding1D()
        pos_encoding = position_encoder(num_visualized).numpy()

        plt.pcolormesh(pos_encoding[0], cmap = 'RdBu')
        plt.xlabel('Depth')
        plt.xlim((0, 512)) # Position dim 
        plt.ylabel('Positiom in Sequence')
        plt.colorbar() 
        plt.show()

class PositionalEncoding2D(object):
    """
    Implementation of 2d masked positional encodings as a NN layers 
    """

    def __init__(
        self, 
        position_dim = 64, 
        temperature  = 10000, 
        normalize    = False, 
        scale        = None,
    ):
        super().__init__()
        self.position_dim = position_dim 
        self.temperature  = temperature 
        self.normalize    = normalize 
        
        if scale is not None and normalize is False : 
            raise ValueError('normalize shoule be True if scale is passed')
        if scale is None : 
            scale = 2 * math.pi

        self.scale = scale  

    def __call__(self, mask): 
        
        """
        
        :param mask: Boolean tensor of shape [batch_size, width, height] with ones 
        in pixels that belong to the padding and zero in valid pixels.
        :returns : 
           tensor of shape [batch_size, 2 * position_dim, width, height]
        """
        not_mask = ~mask 

        y_embed  = not_mask.cumsum(1, dtype = torch.float32)
        x_embed  = not_mask.cumsum(2, dtype = torch.float32)

        if self.normalize : 
            eps = 1e-6 
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale 
        
        dim = torch.arange(self.position_dim, dtype = torch.float32)
        dim = self.temperature ** (2 * (dim // 2) / self.position_dim)

        pox_x = x_embed[:, :, :, None] / dim # (batch_size, width, height, position_dim)
        pox_y = y_embed[:, :, :, None] / dim # (batch_size, width, height, position_dim)

        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim = 4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim = 4).flatten(3)
       
        pos = torch.cat((pos_y, pos_x), dim = 3).permute(0, 3, 1, 2)

        return pos 
    
    @staticmethod
    def visualize_2d_encodings():
        mask = torch.BoolTensor(1, 32, 32).fill_(False)
        pos_encodings_gen = PositionalEncoding2D(position_dim = 128, normalize = True)

        encodings = pos_encodings_gen(mask).numpy()
        print('Shape of encodings', encodings.shape)
        # visualize the first frequency channel for x and y
        y_encodings = encodings[0,   0, :, :]
        x_encodings = encodings[0, 128, : ,:]

        plt.matshow(x_encodings, cmap = plt.get_cmap('jet'))
        plt.matshow(y_encodings, cmap = plt.get_cmap('jet'))
        plt.show()
            
