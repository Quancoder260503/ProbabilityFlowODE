import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms as transforms


class InverseToTensor:
    """
    Inverse of transforms.ToTensor()
    Converts a tensor (range [0, 1] or [-1, 1]) back to PIL Image
    """
    def __init__(self, tensor_min=0.0, tensor_max=1.0):
        """
        Args:
            tensor_min: Minimum value in the tensor (default 0.0 for [0, 1] range)
            tensor_max: Maximum value in the tensor (default 1.0 for [0, 1] range)
        """
        self.tensor_min = tensor_min
        self.tensor_max = tensor_max
    
    def __call__(self, tensor):
        """
        Args:
            tensor: Tensor of shape (C, H, W) with values in [tensor_min, tensor_max]
        
        Returns:
            PIL Image
        """
        if not isinstance(tensor, torch.Tensor):
            tensor = torch.from_numpy(tensor)
        
        # Clone to avoid modifying the original tensor
        tensor = tensor.clone()
        
        # Normalize tensor from [tensor_min, tensor_max] to [0, 1]
        tensor = (tensor - self.tensor_min) / (self.tensor_max - self.tensor_min)
        
        # Clamp values to [0, 1] to handle numerical errors
        tensor = torch.clamp(tensor, 0, 1)
        
        # Convert to numpy and transpose from (C, H, W) to (H, W, C)
        if tensor.device.type == 'cuda':
            tensor = tensor.cpu()
        
        numpy_array = tensor.numpy()
        
        # Handle both single channel and multi-channel images
        if numpy_array.ndim == 3:
            numpy_array = np.transpose(numpy_array, (1, 2, 0))
            # Remove channel dimension if it's 1 (grayscale)
            if numpy_array.shape[2] == 1:
                numpy_array = numpy_array.squeeze(axis=2)
        
        # Convert to uint8
        numpy_array = (numpy_array * 255).astype(np.uint8)
        
        # Convert to PIL Image
        if numpy_array.ndim == 3:
            pil_image = Image.fromarray(numpy_array, mode='RGB')
        else:
            pil_image = Image.fromarray(numpy_array, mode='L')
        
        return pil_image


class InverseResize:
    """
    Inverse of transforms.Resize()
    Resizes image back to original size
    """
    def __init__(self, original_size):
        """
        Args:
            original_size: Original size before resize (as tuple (height, width))
        """
        if isinstance(original_size, int):
            self.original_size = (original_size, original_size)
        else:
            self.original_size = original_size
    
    def __call__(self, image):
        """
        Args:
            image: PIL Image or tensor
        
        Returns:
            Resized PIL Image or tensor
        """
        if isinstance(image, torch.Tensor):
            # Tensor: (C, H, W) -> (1, C, H, W) for interpolation
            if image.ndim == 3:
                image = image.unsqueeze(0)
            
            resized = F.interpolate(
                image, 
                size=self.original_size, 
                mode='bilinear', 
                align_corners=False
            )
            return resized.squeeze(0) if image.shape[0] == 1 else resized
        else:
            # PIL Image
            return image.resize(self.original_size, Image.Resampling.BILINEAR)


def inverse_normalize(tensor, mean, std):
    """
    Inverse of transforms.Normalize()
    
    Args:
        tensor: Tensor to denormalize (C, H, W)
        mean: Mean values used in normalization
        std: Std values used in normalization
    
    Returns:
        Denormalized tensor
    """
    tensor = tensor.clone()
    mean = torch.tensor(mean).view(-1, 1, 1)
    std = torch.tensor(std).view(-1, 1, 1)
    
    if tensor.device.type == 'cuda':
        mean = mean.to(tensor.device)
        std = std.to(tensor.device)
    
    return tensor * std + mean


def tensor_to_image(tensor, tensor_min=0.0, tensor_max=1.0):
    """
    Quick conversion from tensor to PIL Image
    
    Args:
        tensor: Tensor of shape (C, H, W) or (B, C, H, W)
        tensor_min: Minimum value in tensor
        tensor_max: Maximum value in tensor
    
    Returns:
        PIL Image or list of PIL Images
    """
    inverse_to_tensor = InverseToTensor(tensor_min=tensor_min, tensor_max=tensor_max)
    
    if tensor.dim() == 4:
        # Batch of tensors
        return [inverse_to_tensor(t) for t in tensor]
    else:
        # Single tensor
        return inverse_to_tensor(tensor)


def get_inverse_transforms(original_image_size, use_normalization=False, 
                          mean=None, std=None, tensor_min=0.0, tensor_max=1.0):
    """
    Create a composite inverse transform function
    
    Args:
        original_image_size: Original image size before any transforms
        use_normalization: Whether normalization was applied
        mean: Mean used in normalization (if applicable)
        std: Std used in normalization (if applicable)
        tensor_min: Minimum value in tensor (default 0.0)
        tensor_max: Maximum value in tensor (default 1.0)
    
    Returns:
        Function that applies inverse transforms
    """
    def inverse_transform(tensor):
        """
        Apply inverse transforms to tensor
        
        Args:
            tensor: Tensor of shape (C, H, W)
        
        Returns:
            PIL Image
        """
        if use_normalization and mean is not None and std is not None:
            tensor = inverse_normalize(tensor, mean, std)
        
        # Convert tensor to PIL Image
        image = InverseToTensor(tensor_min=tensor_min, tensor_max=tensor_max)(tensor)
        
        # Resize back to original size
        inverse_resize = InverseResize(original_image_size)
        image = inverse_resize(image)
        
        return image
    
    return inverse_transform
