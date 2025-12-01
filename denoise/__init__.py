"""
SOTA Low-Light Denoising Module for TextureNoise Project

This module provides state-of-the-art denoising methods for low-light
and real-world noisy images, serving as groundtruth generation for
MCTF artifact detection.

Key Components:
- LowLightDenoiser: Unified interface for all denoising models
- DenoiseAndEvaluate: Integration with MCTF artifact detector
- Models: NAFNet, Restormer, Hybrid architectures
- Metrics: PSNR, SSIM, and other quality metrics

Quick Start:
    >>> from denoise import LowLightDenoiser
    >>> denoiser = LowLightDenoiser(model='hybrid', device='cuda')
    >>> clean_image = denoiser.denoise(noisy_image)

Integration with MCTF:
    >>> from denoise import DenoiseAndEvaluate
    >>> pipeline = DenoiseAndEvaluate(denoiser_model='hybrid')
    >>> results = pipeline.evaluate_mctf(
    ...     mctf_filtered=your_mctf_result,
    ...     noisy_current=frame_n,
    ...     noisy_reference=frame_n_minus_1,
    ...     optical_flow=flow
    ... )
"""

from .denoiser import LowLightDenoiser, BaseDenoiser
from .integration import DenoiseAndEvaluate
from .models import (
    NAFNet, nafnet_width32, nafnet_width64,
    Restormer, restormer_small, restormer_base,
    HybridDenoiser, hybrid_denoiser_small, hybrid_denoiser_base
)
from .utils import (
    calculate_psnr,
    calculate_ssim,
    calculate_mae,
    calculate_rmse,
    MetricsCalculator
)

__version__ = '1.0.0'

__all__ = [
    # Main interfaces
    'LowLightDenoiser',
    'BaseDenoiser',
    'DenoiseAndEvaluate',

    # Models
    'NAFNet',
    'nafnet_width32',
    'nafnet_width64',
    'Restormer',
    'restormer_small',
    'restormer_base',
    'HybridDenoiser',
    'hybrid_denoiser_small',
    'hybrid_denoiser_base',

    # Metrics
    'calculate_psnr',
    'calculate_ssim',
    'calculate_mae',
    'calculate_rmse',
    'MetricsCalculator',
]
