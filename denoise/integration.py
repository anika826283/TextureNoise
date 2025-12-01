"""
Integration Module: SOTA Denoiser + MCTF Artifact Detector

Provides a unified pipeline for:
1. Generating high-quality denoised groundtruth using SOTA methods
2. Evaluating MCTF denoising artifacts
3. Comparing MCTF results against SOTA baselines
"""

import numpy as np
from typing import Dict, Any, Optional, List
import warnings

from mctf_artifact_detector import MCTFArtifactDetector
from .denoiser import LowLightDenoiser
from .utils.metrics import calculate_psnr, calculate_ssim


class DenoiseAndEvaluate:
    """
    Integrated pipeline for denoising and artifact evaluation

    This class combines SOTA denoising methods with MCTF artifact detection
    to provide comprehensive quality assessment.

    Usage:
        >>> pipeline = DenoiseAndEvaluate(
        ...     denoiser_model='hybrid',
        ...     device='cuda'
        ... )
        >>>
        >>> # Generate SOTA denoised groundtruth
        >>> results = pipeline.process_frames(
        ...     noisy_frames=[frame_n_minus_1, frame_n],
        ...     optical_flow=flow
        ... )
        >>>
        >>> print(f"Denoised frame shape: {results['denoised_current'].shape}")
        >>>
        >>> # Evaluate MCTF method against SOTA
        >>> mctf_eval = pipeline.evaluate_mctf(
        ...     mctf_filtered=your_mctf_result,
        ...     noisy_current=frame_n,
        ...     noisy_reference=frame_n_minus_1,
        ...     optical_flow=flow
        ... )
        >>>
        >>> print(f"MCTF vs SOTA PSNR: {mctf_eval['mctf_vs_sota_psnr']:.2f} dB")
    """

    def __init__(self,
                 denoiser_model: str = 'hybrid',
                 device: str = 'cuda',
                 use_amp: bool = True,
                 artifact_detector_params: Optional[Dict] = None):
        """
        Initialize the integrated pipeline

        Args:
            denoiser_model: SOTA denoiser model ('nafnet', 'restormer', 'hybrid')
            device: Computing device ('cuda' or 'cpu')
            use_amp: Use automatic mixed precision for denoiser
            artifact_detector_params: Parameters for MCTF artifact detector
        """
        # Initialize SOTA denoiser
        self.denoiser = LowLightDenoiser(
            model=denoiser_model,
            device=device,
            use_amp=use_amp
        )

        # Initialize artifact detector
        detector_params = artifact_detector_params or {}
        self.artifact_detector = MCTFArtifactDetector(**detector_params)

        self.denoiser_model = denoiser_model
        self.device = device

    def load_denoiser_weights(self, checkpoint_path: str):
        """
        Load pretrained weights for the denoiser

        Args:
            checkpoint_path: Path to checkpoint file
        """
        self.denoiser.load_weights(checkpoint_path)

    def process_frames(self,
                       noisy_frames: List[np.ndarray],
                       optical_flow: Optional[np.ndarray] = None,
                       ground_truth: Optional[np.ndarray] = None,
                       tile_size: Optional[int] = None) -> Dict[str, Any]:
        """
        Process video frames: denoise using SOTA method

        Args:
            noisy_frames: List of [frame_n_minus_1, frame_n] (consecutive noisy frames)
            optical_flow: Optical flow from n-1 to n (optional, for future use)
            ground_truth: Clean ground truth for metric calculation (optional)
            tile_size: Tile size for large images (optional)

        Returns:
            Dictionary containing:
                - 'denoised_reference': Denoised frame n-1
                - 'denoised_current': Denoised frame n
                - 'psnr': PSNR vs ground truth (if provided)
                - 'ssim': SSIM vs ground truth (if provided)
        """
        if len(noisy_frames) != 2:
            raise ValueError(f"Expected 2 frames, got {len(noisy_frames)}")

        ref_frame, current_frame = noisy_frames

        # Denoise both frames using SOTA method
        denoised_ref = self.denoiser.denoise(ref_frame, tile_size=tile_size)
        denoised_current = self.denoiser.denoise(current_frame, tile_size=tile_size)

        results = {
            'denoised_reference': denoised_ref,
            'denoised_current': denoised_current,
        }

        # Calculate metrics if ground truth is provided
        if ground_truth is not None:
            results['psnr'] = calculate_psnr(denoised_current, ground_truth)
            results['ssim'] = calculate_ssim(denoised_current, ground_truth)

        return results

    def evaluate_mctf(self,
                      mctf_filtered: np.ndarray,
                      noisy_current: np.ndarray,
                      noisy_reference: np.ndarray,
                      optical_flow: np.ndarray,
                      use_sota_as_gt: bool = True,
                      ground_truth: Optional[np.ndarray] = None,
                      tile_size: Optional[int] = None) -> Dict[str, Any]:
        """
        Evaluate MCTF denoising method

        Compares MCTF results against:
        1. SOTA denoising method (as pseudo-groundtruth)
        2. Real ground truth (if provided)

        Also detects artifacts in MCTF output.

        Args:
            mctf_filtered: MCTF denoised output
            noisy_current: Current noisy frame
            noisy_reference: Reference noisy frame (previous frame)
            optical_flow: Optical flow from reference to current
            use_sota_as_gt: Use SOTA denoising as pseudo-groundtruth
            ground_truth: Real clean ground truth (optional)
            tile_size: Tile size for large images (optional)

        Returns:
            Dictionary containing:
                - 'sota_denoised': SOTA denoised result (if use_sota_as_gt=True)
                - 'artifacts': Artifact detection results
                - 'mctf_vs_sota_psnr': PSNR (MCTF vs SOTA)
                - 'mctf_vs_sota_ssim': SSIM (MCTF vs SOTA)
                - 'mctf_vs_gt_psnr': PSNR (MCTF vs GT) if GT provided
                - 'mctf_vs_gt_ssim': SSIM (MCTF vs GT) if GT provided
                - 'blur_score': Edge blurring artifact score
                - 'ghost_score': Ghosting artifact score
        """
        results = {}

        # Generate SOTA denoised groundtruth if requested
        if use_sota_as_gt:
            sota_denoised = self.denoiser.denoise(noisy_current, tile_size=tile_size)
            results['sota_denoised'] = sota_denoised

            # Compare MCTF vs SOTA
            results['mctf_vs_sota_psnr'] = calculate_psnr(mctf_filtered, sota_denoised)
            results['mctf_vs_sota_ssim'] = calculate_ssim(mctf_filtered, sota_denoised)

        # Compare MCTF vs real ground truth if provided
        if ground_truth is not None:
            results['mctf_vs_gt_psnr'] = calculate_psnr(mctf_filtered, ground_truth)
            results['mctf_vs_gt_ssim'] = calculate_ssim(mctf_filtered, ground_truth)

        # Detect artifacts in MCTF output
        artifact_results = self.artifact_detector.detect(
            current_frame=noisy_current,
            filtered_frame=mctf_filtered,
            reference_frame=noisy_reference,
            optical_flow=optical_flow
        )

        results['artifacts'] = artifact_results
        results['blur_score'] = artifact_results['blur_score']
        results['ghost_score'] = artifact_results['ghost_score']

        return results

    def batch_evaluate(self,
                       mctf_results: List[np.ndarray],
                       noisy_currents: List[np.ndarray],
                       noisy_references: List[np.ndarray],
                       optical_flows: List[np.ndarray],
                       ground_truths: Optional[List[np.ndarray]] = None,
                       tile_size: Optional[int] = None) -> Dict[str, np.ndarray]:
        """
        Batch evaluation for multiple frames

        Args:
            mctf_results: List of MCTF denoised frames
            noisy_currents: List of current noisy frames
            noisy_references: List of reference noisy frames
            optical_flows: List of optical flows
            ground_truths: List of clean ground truths (optional)
            tile_size: Tile size for large images (optional)

        Returns:
            Dictionary with arrays of metrics:
                - 'psnr_mctf_vs_sota': Array of PSNR values
                - 'ssim_mctf_vs_sota': Array of SSIM values
                - 'blur_scores': Array of blur scores
                - 'ghost_scores': Array of ghost scores
                - 'psnr_mctf_vs_gt': Array of PSNR vs GT (if GT provided)
        """
        num_frames = len(mctf_results)

        if not (len(noisy_currents) == len(noisy_references) == len(optical_flows) == num_frames):
            raise ValueError("All input lists must have the same length")

        if ground_truths is not None and len(ground_truths) != num_frames:
            raise ValueError("Ground truths list must match other inputs")

        # Initialize result arrays
        psnr_vs_sota = np.zeros(num_frames)
        ssim_vs_sota = np.zeros(num_frames)
        blur_scores = np.zeros(num_frames)
        ghost_scores = np.zeros(num_frames)

        if ground_truths is not None:
            psnr_vs_gt = np.zeros(num_frames)
            ssim_vs_gt = np.zeros(num_frames)

        # Process each frame
        for i in range(num_frames):
            gt = ground_truths[i] if ground_truths is not None else None

            eval_result = self.evaluate_mctf(
                mctf_filtered=mctf_results[i],
                noisy_current=noisy_currents[i],
                noisy_reference=noisy_references[i],
                optical_flow=optical_flows[i],
                use_sota_as_gt=True,
                ground_truth=gt,
                tile_size=tile_size
            )

            psnr_vs_sota[i] = eval_result['mctf_vs_sota_psnr']
            ssim_vs_sota[i] = eval_result['mctf_vs_sota_ssim']
            blur_scores[i] = eval_result['blur_score']
            ghost_scores[i] = eval_result['ghost_score']

            if ground_truths is not None:
                psnr_vs_gt[i] = eval_result['mctf_vs_gt_psnr']
                ssim_vs_gt[i] = eval_result['mctf_vs_gt_ssim']

        results = {
            'psnr_mctf_vs_sota': psnr_vs_sota,
            'ssim_mctf_vs_sota': ssim_vs_sota,
            'blur_scores': blur_scores,
            'ghost_scores': ghost_scores,
        }

        if ground_truths is not None:
            results['psnr_mctf_vs_gt'] = psnr_vs_gt
            results['ssim_mctf_vs_gt'] = ssim_vs_gt

        return results


if __name__ == '__main__':
    # Simple test
    print("Testing DenoiseAndEvaluate pipeline...")

    # Create synthetic test data
    np.random.seed(42)
    h, w = 256, 256

    noisy_ref = np.random.rand(h, w, 3).astype(np.float32) * 255
    noisy_cur = np.random.rand(h, w, 3).astype(np.float32) * 255
    flow = np.random.randn(h, w, 2).astype(np.float32)

    # Initialize pipeline
    pipeline = DenoiseAndEvaluate(denoiser_model='nafnet', device='cpu')

    # Test process_frames
    print("\n1. Testing process_frames...")
    results = pipeline.process_frames([noisy_ref, noisy_cur])
    print(f"   Denoised current shape: {results['denoised_current'].shape}")

    # Test evaluate_mctf
    print("\n2. Testing evaluate_mctf...")
    mctf_filtered = noisy_cur + np.random.randn(h, w, 3).astype(np.float32) * 5
    eval_results = pipeline.evaluate_mctf(
        mctf_filtered=mctf_filtered,
        noisy_current=noisy_cur,
        noisy_reference=noisy_ref,
        optical_flow=flow
    )
    print(f"   MCTF vs SOTA PSNR: {eval_results['mctf_vs_sota_psnr']:.2f} dB")
    print(f"   Blur score: {eval_results['blur_score']:.4f}")

    print("\nAll tests passed!")
