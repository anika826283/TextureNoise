"""
Image Quality Metrics for Denoising Evaluation

Provides common metrics for evaluating denoising performance:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- LPIPS (Learned Perceptual Image Patch Similarity) - optional
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from typing import Union, Tuple
import warnings


def calculate_psnr(img1: np.ndarray, img2: np.ndarray, data_range: float = 255.0) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR)

    Args:
        img1: First image (H, W) or (H, W, C)
        img2: Second image (H, W) or (H, W, C)
        data_range: Maximum possible pixel value (255 for uint8, 1.0 for float)

    Returns:
        PSNR value in dB

    Example:
        >>> noisy = np.random.rand(256, 256, 3) * 255
        >>> clean = noisy + np.random.randn(256, 256, 3) * 10
        >>> psnr = calculate_psnr(clean, noisy)
        >>> print(f"PSNR: {psnr:.2f} dB")
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Input images must have the same shape. Got {img1.shape} and {img2.shape}")

    # Convert to float if needed
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    # Calculate MSE
    mse = np.mean((img1 - img2) ** 2)

    if mse == 0:
        return float('inf')

    # Calculate PSNR
    psnr = 20 * np.log10(data_range / np.sqrt(mse))

    return psnr


def calculate_ssim(img1: np.ndarray,
                   img2: np.ndarray,
                   data_range: float = 255.0,
                   win_size: int = 11,
                   K1: float = 0.01,
                   K2: float = 0.03,
                   multichannel: bool = None) -> float:
    """
    Calculate Structural Similarity Index (SSIM)

    Args:
        img1: First image (H, W) or (H, W, C)
        img2: Second image (H, W) or (H, W, C)
        data_range: Maximum possible pixel value
        win_size: Size of the Gaussian window
        K1: Algorithm parameter (default 0.01)
        K2: Algorithm parameter (default 0.03)
        multichannel: Whether to compute SSIM for each channel separately

    Returns:
        SSIM value (between -1 and 1, higher is better)

    Example:
        >>> img1 = np.random.rand(256, 256, 3) * 255
        >>> img2 = img1 + np.random.randn(256, 256, 3) * 5
        >>> ssim = calculate_ssim(img1, img2)
        >>> print(f"SSIM: {ssim:.4f}")
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Input images must have the same shape. Got {img1.shape} and {img2.shape}")

    # Auto-detect multichannel
    if multichannel is None:
        multichannel = (img1.ndim == 3 and img1.shape[2] > 1)

    # Convert to float
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    # Constants
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    # Gaussian window
    sigma = 1.5
    truncate = (win_size - 1) / (2 * sigma)

    if multichannel:
        # Compute SSIM for each channel
        ssims = []
        for i in range(img1.shape[2]):
            ssim_val = _ssim_single_channel(
                img1[:, :, i], img2[:, :, i],
                sigma, truncate, C1, C2
            )
            ssims.append(ssim_val)
        return np.mean(ssims)
    else:
        return _ssim_single_channel(img1, img2, sigma, truncate, C1, C2)


def _ssim_single_channel(img1: np.ndarray,
                         img2: np.ndarray,
                         sigma: float,
                         truncate: float,
                         C1: float,
                         C2: float) -> float:
    """Helper function to compute SSIM for a single channel"""

    # Mean
    mu1 = gaussian_filter(img1, sigma=sigma, truncate=truncate, mode='reflect')
    mu2 = gaussian_filter(img2, sigma=sigma, truncate=truncate, mode='reflect')

    # Variance
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = gaussian_filter(img1 ** 2, sigma=sigma, truncate=truncate, mode='reflect') - mu1_sq
    sigma2_sq = gaussian_filter(img2 ** 2, sigma=sigma, truncate=truncate, mode='reflect') - mu2_sq
    sigma12 = gaussian_filter(img1 * img2, sigma=sigma, truncate=truncate, mode='reflect') - mu1_mu2

    # SSIM formula
    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / denominator

    return np.mean(ssim_map)


def calculate_mae(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error (MAE)

    Args:
        img1: First image
        img2: Second image

    Returns:
        MAE value
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Input images must have the same shape")

    return np.mean(np.abs(img1.astype(np.float64) - img2.astype(np.float64)))


def calculate_rmse(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error (RMSE)

    Args:
        img1: First image
        img2: Second image

    Returns:
        RMSE value
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Input images must have the same shape")

    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    return np.sqrt(mse)


def batch_psnr(imgs1: np.ndarray, imgs2: np.ndarray, data_range: float = 255.0) -> np.ndarray:
    """
    Calculate PSNR for a batch of images

    Args:
        imgs1: Batch of images (B, H, W, C) or (B, H, W)
        imgs2: Batch of images (B, H, W, C) or (B, H, W)
        data_range: Maximum possible pixel value

    Returns:
        Array of PSNR values for each image pair
    """
    if imgs1.shape != imgs2.shape:
        raise ValueError(f"Input batches must have the same shape")

    batch_size = imgs1.shape[0]
    psnrs = np.zeros(batch_size)

    for i in range(batch_size):
        psnrs[i] = calculate_psnr(imgs1[i], imgs2[i], data_range)

    return psnrs


def batch_ssim(imgs1: np.ndarray, imgs2: np.ndarray, data_range: float = 255.0) -> np.ndarray:
    """
    Calculate SSIM for a batch of images

    Args:
        imgs1: Batch of images (B, H, W, C) or (B, H, W)
        imgs2: Batch of images (B, H, W, C) or (B, H, W)
        data_range: Maximum possible pixel value

    Returns:
        Array of SSIM values for each image pair
    """
    if imgs1.shape != imgs2.shape:
        raise ValueError(f"Input batches must have the same shape")

    batch_size = imgs1.shape[0]
    ssims = np.zeros(batch_size)

    for i in range(batch_size):
        ssims[i] = calculate_ssim(imgs1[i], imgs2[i], data_range)

    return ssims


class MetricsCalculator:
    """
    Convenient class for calculating multiple metrics at once

    Example:
        >>> calculator = MetricsCalculator()
        >>> metrics = calculator.compute_all(denoised, ground_truth)
        >>> print(f"PSNR: {metrics['psnr']:.2f} dB")
        >>> print(f"SSIM: {metrics['ssim']:.4f}")
    """

    def __init__(self, data_range: float = 255.0):
        """
        Args:
            data_range: Maximum possible pixel value (255 for uint8, 1.0 for float)
        """
        self.data_range = data_range

    def compute_all(self, img1: np.ndarray, img2: np.ndarray) -> dict:
        """
        Compute all available metrics

        Args:
            img1: First image
            img2: Second image

        Returns:
            Dictionary containing all metrics
        """
        metrics = {
            'psnr': calculate_psnr(img1, img2, self.data_range),
            'ssim': calculate_ssim(img1, img2, self.data_range),
            'mae': calculate_mae(img1, img2),
            'rmse': calculate_rmse(img1, img2),
        }

        return metrics

    def compute_psnr(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute PSNR"""
        return calculate_psnr(img1, img2, self.data_range)

    def compute_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """Compute SSIM"""
        return calculate_ssim(img1, img2, self.data_range)


if __name__ == '__main__':
    # Simple test
    np.random.seed(42)

    # Generate test images
    img1 = np.random.rand(256, 256, 3) * 255
    img2 = img1 + np.random.randn(256, 256, 3) * 10  # Add noise

    # Calculate metrics
    psnr = calculate_psnr(img1, img2)
    ssim = calculate_ssim(img1, img2)
    mae = calculate_mae(img1, img2)
    rmse = calculate_rmse(img1, img2)

    print(f"PSNR: {psnr:.2f} dB")
    print(f"SSIM: {ssim:.4f}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

    # Test with MetricsCalculator
    calculator = MetricsCalculator()
    metrics = calculator.compute_all(img1, img2)
    print("\nUsing MetricsCalculator:")
    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.4f}")
