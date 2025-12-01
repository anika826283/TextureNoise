#!/usr/bin/env python3
"""
Generate Denoised Groundtruth using SOTA Low-Light Denoiser

This script processes a directory of noisy images and generates
high-quality denoised outputs using state-of-the-art denoising methods.

Usage:
    python scripts/generate_groundtruth.py \
        --input_dir /path/to/noisy/frames \
        --output_dir /path/to/groundtruth \
        --model hybrid \
        --device cuda

    python scripts/generate_groundtruth.py \
        --input_dir ./test_images \
        --output_dir ./denoised \
        --model nafnet \
        --checkpoint ./pretrained/nafnet_sidd.pth \
        --tile_size 512

Arguments:
    --input_dir: Directory containing noisy images
    --output_dir: Directory to save denoised images
    --model: Denoiser model (nafnet, restormer, hybrid)
    --checkpoint: Path to pretrained checkpoint (optional)
    --device: Device to use (cuda or cpu)
    --tile_size: Tile size for large images (optional)
    --format: Output format (png, jpg, tiff)
"""

import argparse
import os
import sys
from pathlib import Path
from tqdm import tqdm
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import cv2
except ImportError:
    print("Error: OpenCV not installed. Please run: pip install opencv-python")
    sys.exit(1)

from denoise import LowLightDenoiser
from denoise.utils import calculate_psnr, calculate_ssim


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Generate denoised groundtruth using SOTA methods',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python scripts/generate_groundtruth.py \\
      --input_dir ./noisy_images \\
      --output_dir ./denoised

  # With custom model and checkpoint
  python scripts/generate_groundtruth.py \\
      --input_dir ./test_images \\
      --output_dir ./results \\
      --model hybrid \\
      --checkpoint ./pretrained/hybrid_lowlight.pth \\
      --device cuda

  # For large images (use tiling)
  python scripts/generate_groundtruth.py \\
      --input_dir ./high_res \\
      --output_dir ./denoised_high_res \\
      --tile_size 512 \\
      --tile_overlap 64
        """
    )

    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Directory containing noisy images'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save denoised images'
    )

    parser.add_argument(
        '--model',
        type=str,
        default='hybrid',
        choices=['nafnet', 'restormer', 'hybrid'],
        help='Denoiser model to use (default: hybrid)'
    )

    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to pretrained checkpoint (optional)'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to use (default: cuda)'
    )

    parser.add_argument(
        '--tile_size',
        type=int,
        default=None,
        help='Tile size for processing large images (optional)'
    )

    parser.add_argument(
        '--tile_overlap',
        type=int,
        default=64,
        help='Overlap between tiles (default: 64)'
    )

    parser.add_argument(
        '--format',
        type=str,
        default='png',
        choices=['png', 'jpg', 'jpeg', 'tiff'],
        help='Output image format (default: png)'
    )

    parser.add_argument(
        '--quality',
        type=int,
        default=95,
        help='JPEG quality if format is jpg (default: 95)'
    )

    parser.add_argument(
        '--ground_truth_dir',
        type=str,
        default=None,
        help='Directory with clean ground truth for metric calculation (optional)'
    )

    parser.add_argument(
        '--pattern',
        type=str,
        default='*.png,*.jpg,*.jpeg,*.tiff,*.bmp',
        help='File pattern to match (default: *.png,*.jpg,*.jpeg,*.tiff,*.bmp)'
    )

    return parser.parse_args()


def get_image_files(input_dir: str, pattern: str) -> list:
    """Get list of image files from directory"""
    input_path = Path(input_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Parse pattern
    patterns = [p.strip() for p in pattern.split(',')]

    # Collect all matching files
    image_files = []
    for pat in patterns:
        image_files.extend(input_path.glob(pat))

    # Sort for consistent ordering
    image_files = sorted(image_files)

    return image_files


def main():
    """Main function"""
    args = parse_args()

    print("=" * 70)
    print("SOTA Low-Light Denoiser - Groundtruth Generation")
    print("=" * 70)
    print(f"Input directory:  {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Model:            {args.model}")
    print(f"Device:           {args.device}")
    if args.checkpoint:
        print(f"Checkpoint:       {args.checkpoint}")
    if args.tile_size:
        print(f"Tile size:        {args.tile_size} (overlap: {args.tile_overlap})")
    print("=" * 70)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize denoiser
    print(f"\nLoading {args.model} model...")
    denoiser = LowLightDenoiser(
        model=args.model,
        device=args.device,
        use_amp=True
    )

    # Load checkpoint if provided
    if args.checkpoint:
        print(f"Loading checkpoint from {args.checkpoint}...")
        denoiser.load_weights(args.checkpoint)
    else:
        print("Using randomly initialized weights (no checkpoint provided)")
        print("Note: For best results, provide a pretrained checkpoint")

    # Get input files
    print("\nScanning input directory...")
    input_files = get_image_files(args.input_dir, args.pattern)

    if len(input_files) == 0:
        print(f"Error: No images found in {args.input_dir}")
        print(f"Patterns searched: {args.pattern}")
        sys.exit(1)

    print(f"Found {len(input_files)} images")

    # Check if ground truth directory exists
    has_ground_truth = False
    if args.ground_truth_dir:
        gt_path = Path(args.ground_truth_dir)
        if gt_path.exists():
            has_ground_truth = True
            print(f"Ground truth directory found: {args.ground_truth_dir}")
            print("Will calculate PSNR and SSIM metrics")

    # Initialize metrics storage
    if has_ground_truth:
        psnr_values = []
        ssim_values = []

    # Process each image
    print("\nProcessing images...")
    for img_path in tqdm(input_files, desc="Denoising"):
        try:
            # Read image
            noisy = cv2.imread(str(img_path))
            if noisy is None:
                print(f"\nWarning: Failed to read {img_path}, skipping...")
                continue

            noisy_rgb = cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB)

            # Denoise
            denoised_rgb = denoiser.denoise(
                noisy_rgb,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap
            )

            # Convert back to BGR for saving
            denoised_bgr = cv2.cvtColor(denoised_rgb, cv2.COLOR_RGB2BGR)

            # Save result
            output_path = Path(args.output_dir) / f"{img_path.stem}.{args.format}"

            if args.format in ['jpg', 'jpeg']:
                cv2.imwrite(
                    str(output_path),
                    denoised_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, args.quality]
                )
            else:
                cv2.imwrite(str(output_path), denoised_bgr)

            # Calculate metrics if ground truth exists
            if has_ground_truth:
                gt_path = Path(args.ground_truth_dir) / img_path.name
                if gt_path.exists():
                    gt = cv2.imread(str(gt_path))
                    if gt is not None:
                        gt_rgb = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
                        psnr = calculate_psnr(denoised_rgb, gt_rgb)
                        ssim = calculate_ssim(denoised_rgb, gt_rgb)
                        psnr_values.append(psnr)
                        ssim_values.append(ssim)

        except Exception as e:
            print(f"\nError processing {img_path}: {str(e)}")
            continue

    # Print summary
    print("\n" + "=" * 70)
    print("Processing complete!")
    print("=" * 70)
    print(f"Processed: {len(input_files)} images")
    print(f"Saved to:  {args.output_dir}")

    if has_ground_truth and len(psnr_values) > 0:
        print("\nMetrics (vs ground truth):")
        print(f"  Average PSNR: {np.mean(psnr_values):.2f} dB (±{np.std(psnr_values):.2f})")
        print(f"  Average SSIM: {np.mean(ssim_values):.4f} (±{np.std(ssim_values):.4f})")

    print("=" * 70)


if __name__ == '__main__':
    main()
