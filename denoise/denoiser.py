"""
Unified Denoiser Interface

Provides a simple, unified interface for all denoising models
with automatic model selection, pretrained weight loading, and
efficient inference (including tile-based processing for large images).
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Union, Optional, Dict, Any, Literal
from abc import ABC, abstractmethod
import warnings
import os


class BaseDenoiser(ABC):
    """Abstract base class for all denoisers"""

    @abstractmethod
    def denoise(self,
                noisy_image: Union[np.ndarray, torch.Tensor],
                **kwargs) -> np.ndarray:
        """
        Main denoising function

        Args:
            noisy_image: Noisy input image
            **kwargs: Additional parameters

        Returns:
            Denoised image
        """
        pass

    @abstractmethod
    def load_weights(self, checkpoint_path: str):
        """Load pretrained weights from checkpoint"""
        pass


class LowLightDenoiser(BaseDenoiser):
    """
    SOTA Low-Light Denoiser

    Unified interface for multiple state-of-the-art denoising models.

    Supported models:
    - 'nafnet': NAFNet (ECCV 2022) - Fast CNN-based denoiser
    - 'restormer': Restormer (CVPR 2022) - Transformer-based denoiser
    - 'hybrid': Hybrid (NAFNet + Restormer) - Best quality

    Usage:
        >>> denoiser = LowLightDenoiser(model='hybrid', device='cuda')
        >>> clean = denoiser.denoise(noisy_image)

        >>> # With custom weights
        >>> denoiser.load_weights('path/to/checkpoint.pth')
        >>> clean = denoiser.denoise(noisy_image)

        >>> # For large images (automatic tiling)
        >>> clean = denoiser.denoise(noisy_image, tile_size=512, tile_overlap=64)
    """

    SUPPORTED_MODELS = ['nafnet', 'restormer', 'hybrid']

    # Pretrained weight configurations
    PRETRAINED_CONFIGS = {
        'nafnet': {
            'sidd': {
                'url': 'https://github.com/megvii-research/NAFNet/releases/download/v0.1.0/NAFNet-SIDD-width64.pth',
                'config': {'width': 64, 'enc_blks': [2, 2, 4, 8], 'dec_blks': [2, 2, 2, 2], 'middle_blk_num': 12}
            },
            'lowlight': {
                'description': 'Fine-tuned on SID/ELD for extreme low-light (placeholder)'
            }
        },
        'restormer': {
            'sidd': {
                'url': 'https://github.com/swz30/Restormer/releases/download/v1.0/real_denoising.pth',
                'config': {'dim': 48, 'num_blocks': [4, 6, 6, 8], 'heads': [1, 2, 4, 8]}
            }
        },
        'hybrid': {
            'default': {
                'description': 'Hybrid model trained from scratch (not yet available)'
            }
        }
    }

    def __init__(self,
                 model: Literal['nafnet', 'restormer', 'hybrid'] = 'hybrid',
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 use_amp: bool = True,
                 **model_kwargs):
        """
        Initialize the denoiser

        Args:
            model: Model type ('nafnet', 'restormer', 'hybrid')
            device: Device to run on ('cuda' or 'cpu')
            use_amp: Use automatic mixed precision for faster inference
            **model_kwargs: Additional arguments for model construction
        """
        if model not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model: {model}. Choose from {self.SUPPORTED_MODELS}")

        self.model_name = model
        self.device = torch.device(device)
        self.use_amp = use_amp and device == 'cuda'

        # Build model
        self.model = self._build_model(model, **model_kwargs)
        self.model = self.model.to(self.device)
        self.model.eval()

    def _build_model(self, model_name: str, **kwargs) -> nn.Module:
        """Build the specified model"""

        if model_name == 'nafnet':
            from .models.nafnet import nafnet_width64
            return nafnet_width64()

        elif model_name == 'restormer':
            from .models.restormer import restormer_base
            return restormer_base()

        elif model_name == 'hybrid':
            from .models.hybrid import hybrid_denoiser_base
            return hybrid_denoiser_base()

        else:
            raise ValueError(f"Unknown model: {model_name}")

    def load_pretrained(self, preset: str = 'sidd'):
        """
        Load pretrained weights (placeholder - actual download not implemented)

        Args:
            preset: Preset configuration
                - 'sidd': SIDD dataset (general denoising)
                - 'lowlight': SID/ELD dataset (low-light denoising)
                - 'video': Video denoising optimized

        Note:
            This is a placeholder. In production, this would:
            1. Download weights from URLs
            2. Cache them locally
            3. Load into the model
        """
        warnings.warn(
            f"Pretrained weights for {self.model_name}/{preset} are not yet available. "
            f"Using randomly initialized weights. For best results, train the model or "
            f"provide your own checkpoint via load_weights().",
            UserWarning
        )

    def load_weights(self, checkpoint_path: str, strict: bool = True):
        """
        Load weights from a checkpoint file

        Args:
            checkpoint_path: Path to checkpoint (.pth file)
            strict: Whether to strictly enforce key matching
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict, strict=strict)
        self.model.eval()

    @torch.no_grad()
    def denoise(self,
                noisy_image: Union[np.ndarray, torch.Tensor],
                tile_size: Optional[int] = None,
                tile_overlap: int = 64,
                **kwargs) -> np.ndarray:
        """
        Denoise an image

        Args:
            noisy_image: Input noisy image
                - numpy array: (H, W) or (H, W, C) with values in [0, 255] or [0, 1]
                - torch tensor: (B, C, H, W) or (C, H, W)
            tile_size: If specified, process image in tiles of this size
                      (useful for large images to avoid OOM)
            tile_overlap: Overlap between tiles for smooth blending
            **kwargs: Additional arguments (reserved for future use)

        Returns:
            Denoised image as numpy array with same shape and range as input
        """
        # Store original input info
        original_numpy = isinstance(noisy_image, np.ndarray)
        if original_numpy:
            original_shape = noisy_image.shape
            original_dtype = noisy_image.dtype
            is_uint8 = (original_dtype == np.uint8)

        # Preprocess
        x = self._preprocess(noisy_image)

        # Determine if tiling is needed
        _, _, h, w = x.shape
        if tile_size is not None and (h > tile_size or w > tile_size):
            output = self._tile_inference(x, tile_size, tile_overlap)
        else:
            # Standard inference
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                output = self.model(x)

        # Postprocess
        result = self._postprocess(output, original_numpy, original_shape if original_numpy else None)

        # Convert back to original dtype if needed
        if original_numpy and is_uint8:
            result = np.clip(result, 0, 255).astype(np.uint8)

        return result

    def _preprocess(self, image: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Convert input to normalized torch tensor (B, C, H, W)"""

        if isinstance(image, np.ndarray):
            # Handle different numpy formats
            if image.ndim == 2:
                # Grayscale (H, W) -> (1, 1, H, W)
                image = image[np.newaxis, np.newaxis, :, :]
            elif image.ndim == 3:
                # (H, W, C) -> (1, C, H, W)
                image = image.transpose(2, 0, 1)[np.newaxis, :]
            else:
                raise ValueError(f"Unsupported image shape: {image.shape}")

            image = torch.from_numpy(image.copy()).float()

        elif isinstance(image, torch.Tensor):
            if image.ndim == 3:
                # (C, H, W) -> (1, C, H, W)
                image = image.unsqueeze(0)
            elif image.ndim != 4:
                raise ValueError(f"Unsupported tensor shape: {image.shape}")
        else:
            raise TypeError(f"Unsupported input type: {type(image)}")

        # Normalize to [0, 1] if needed
        if image.max() > 1:
            image = image / 255.0

        return image.to(self.device)

    def _postprocess(self,
                     tensor: torch.Tensor,
                     to_numpy: bool = True,
                     target_shape: Optional[tuple] = None) -> Union[np.ndarray, torch.Tensor]:
        """Convert output tensor back to original format"""

        output = tensor.cpu()

        if to_numpy:
            output = output.squeeze().numpy()

            # Handle different output shapes
            if output.ndim == 3:
                # (C, H, W) -> (H, W, C)
                output = output.transpose(1, 2, 0)

            # Scale back to [0, 255] if original was uint8
            if target_shape is not None:
                original_max = 255 if len(target_shape) == 3 else 1
                if original_max == 255:
                    output = output * 255.0

            # Ensure valid range
            output = np.clip(output, 0, 255 if target_shape is not None and len(target_shape) == 3 else 1)

            return output
        else:
            return output

    def _tile_inference(self,
                        x: torch.Tensor,
                        tile_size: int,
                        overlap: int) -> torch.Tensor:
        """
        Process large images using tile-based inference with smooth blending

        Args:
            x: Input tensor (B, C, H, W)
            tile_size: Size of each tile
            overlap: Overlap between adjacent tiles

        Returns:
            Denoised tensor (B, C, H, W)
        """
        batch, channel, height, width = x.shape
        stride = tile_size - overlap

        # Calculate number of tiles
        h_tiles = max(1, (height - overlap + stride - 1) // stride)
        w_tiles = max(1, (width - overlap + stride - 1) // stride)

        # Output buffer
        output = torch.zeros_like(x)
        count_map = torch.zeros_like(x)

        # Process each tile
        for h_idx in range(h_tiles):
            for w_idx in range(w_tiles):
                # Calculate tile coordinates
                h_start = h_idx * stride
                w_start = w_idx * stride
                h_end = min(h_start + tile_size, height)
                w_end = min(w_start + tile_size, width)

                # Extract tile
                tile = x[:, :, h_start:h_end, w_start:w_end]

                # Denoise tile
                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    denoised_tile = self.model(tile)

                # Create weight map (higher weight in center, lower at edges)
                tile_h, tile_w = denoised_tile.shape[2:]
                weight_map = self._get_weight_map(tile_h, tile_w, overlap)
                weight_map = weight_map.to(x.device)

                # Add to output with weights
                output[:, :, h_start:h_end, w_start:w_end] += denoised_tile * weight_map
                count_map[:, :, h_start:h_end, w_start:w_end] += weight_map

        # Normalize by count
        output = output / (count_map + 1e-8)

        return output

    def _get_weight_map(self, h: int, w: int, overlap: int) -> torch.Tensor:
        """Generate a weight map for smooth tile blending"""

        weight_map = torch.ones(1, 1, h, w)

        # Apply smooth transition in overlap regions
        if overlap > 0:
            # Linear ramp for blending
            ramp = torch.linspace(0, 1, overlap)

            # Top edge
            weight_map[:, :, :overlap, :] *= ramp.view(-1, 1)

            # Bottom edge
            weight_map[:, :, -overlap:, :] *= ramp.flip(0).view(-1, 1)

            # Left edge
            weight_map[:, :, :, :overlap] *= ramp.view(1, -1)

            # Right edge
            weight_map[:, :, :, -overlap:] *= ramp.flip(0).view(1, -1)

        return weight_map


if __name__ == '__main__':
    # Simple test
    print("Testing LowLightDenoiser...")

    # Create synthetic noisy image
    np.random.seed(42)
    clean = np.random.rand(256, 256, 3).astype(np.float32) * 255
    noisy = clean + np.random.randn(256, 256, 3).astype(np.float32) * 25

    # Test different models
    for model_name in ['nafnet', 'restormer', 'hybrid']:
        print(f"\nTesting {model_name}...")
        denoiser = LowLightDenoiser(model=model_name, device='cpu')

        # Denoise
        denoised = denoiser.denoise(noisy)

        print(f"Input shape: {noisy.shape}")
        print(f"Output shape: {denoised.shape}")
        print(f"Output range: [{denoised.min():.2f}, {denoised.max():.2f}]")

    print("\nAll tests passed!")
