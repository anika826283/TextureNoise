"""
Unit Tests for SOTA Low-Light Denoising Module

Tests all components of the denoising module including:
- Model architectures (NAFNet, Restormer, Hybrid)
- Denoiser interface
- Metrics calculation
- Integration with MCTF detector
"""

import unittest
import numpy as np
import torch
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


class TestModels(unittest.TestCase):
    """Test model architectures"""

    def setUp(self):
        """Set up test fixtures"""
        self.device = 'cpu'
        self.batch_size = 1
        self.channels = 3
        self.height = 64
        self.width = 64

    def test_nafnet_forward(self):
        """Test NAFNet forward pass"""
        from denoise.models.nafnet import NAFNet

        model = NAFNet(
            img_channel=3,
            width=32,
            enc_blks=[1, 1, 1, 1],
            dec_blks=[1, 1, 1, 1],
            middle_blk_num=1
        )

        x = torch.randn(self.batch_size, self.channels, self.height, self.width)
        y = model(x)

        self.assertEqual(y.shape, x.shape, "NAFNet output shape mismatch")
        self.assertFalse(torch.isnan(y).any(), "NAFNet output contains NaN")

    def test_restormer_forward(self):
        """Test Restormer forward pass"""
        from denoise.models.restormer import Restormer

        model = Restormer(
            inp_channels=3,
            out_channels=3,
            dim=32,
            num_blocks=[1, 1, 1, 1],
            num_refinement_blocks=1,
            heads=[1, 2, 4, 8]
        )

        x = torch.randn(self.batch_size, self.channels, self.height, self.width)
        y = model(x)

        self.assertEqual(y.shape, x.shape, "Restormer output shape mismatch")
        self.assertFalse(torch.isnan(y).any(), "Restormer output contains NaN")

    def test_hybrid_forward(self):
        """Test Hybrid denoiser forward pass"""
        from denoise.models.hybrid import HybridDenoiser

        model = HybridDenoiser(
            in_channels=3,
            out_channels=3,
            base_channels=16,
            nafnet_blocks=[1, 1, 1, 1],
            restormer_blocks=[1, 1, 1, 1],
            restormer_heads=[1, 2, 4, 8],
            fusion_method='learnable'
        )

        x = torch.randn(self.batch_size, self.channels, self.height, self.width)
        y = model(x)

        self.assertEqual(y.shape, x.shape, "Hybrid output shape mismatch")
        self.assertFalse(torch.isnan(y).any(), "Hybrid output contains NaN")

    def test_model_sizes(self):
        """Test that models can be instantiated with different sizes"""
        from denoise.models.nafnet import nafnet_width32, nafnet_width64
        from denoise.models.restormer import restormer_small, restormer_base
        from denoise.models.hybrid import hybrid_denoiser_small, hybrid_denoiser_base

        models = [
            nafnet_width32(),
            nafnet_width64(),
            restormer_small(),
            restormer_base(),
            hybrid_denoiser_small(),
            hybrid_denoiser_base(),
        ]

        for model in models:
            self.assertIsNotNone(model, f"Failed to instantiate {type(model).__name__}")


class TestDenoiser(unittest.TestCase):
    """Test denoiser interface"""

    def setUp(self):
        """Set up test fixtures"""
        np.random.seed(42)
        self.noisy_image = (np.random.rand(64, 64, 3) * 255).astype(np.float32)

    def test_denoiser_initialization(self):
        """Test denoiser can be initialized with different models"""
        from denoise import LowLightDenoiser

        for model in ['nafnet', 'restormer', 'hybrid']:
            denoiser = LowLightDenoiser(model=model, device='cpu')
            self.assertEqual(denoiser.model_name, model)

    def test_denoise_numpy_input(self):
        """Test denoising with numpy array input"""
        from denoise import LowLightDenoiser

        denoiser = LowLightDenoiser(model='nafnet', device='cpu')
        denoised = denoiser.denoise(self.noisy_image)

        self.assertEqual(denoised.shape, self.noisy_image.shape)
        self.assertTrue(np.isfinite(denoised).all())

    def test_denoise_torch_input(self):
        """Test denoising with torch tensor input"""
        from denoise import LowLightDenoiser

        denoiser = LowLightDenoiser(model='nafnet', device='cpu')
        noisy_tensor = torch.from_numpy(self.noisy_image.transpose(2, 0, 1)).float()
        denoised = denoiser.denoise(noisy_tensor)

        self.assertEqual(denoised.shape, self.noisy_image.shape)
        self.assertTrue(np.isfinite(denoised).all())

    def test_denoise_grayscale(self):
        """Test denoising grayscale images"""
        from denoise import LowLightDenoiser

        denoiser = LowLightDenoiser(model='nafnet', device='cpu')
        grayscale = self.noisy_image[:, :, 0]
        denoised = denoiser.denoise(grayscale)

        self.assertEqual(denoised.shape, grayscale.shape)

    def test_denoise_different_ranges(self):
        """Test denoising with different value ranges"""
        from denoise import LowLightDenoiser

        denoiser = LowLightDenoiser(model='nafnet', device='cpu')

        # Test [0, 255] range
        img_255 = (np.random.rand(32, 32, 3) * 255).astype(np.float32)
        denoised_255 = denoiser.denoise(img_255)
        self.assertTrue(denoised_255.max() <= 255)
        self.assertTrue(denoised_255.min() >= 0)

        # Test [0, 1] range
        img_1 = np.random.rand(32, 32, 3).astype(np.float32)
        denoised_1 = denoiser.denoise(img_1)
        self.assertTrue(denoised_1.max() <= 1.0)
        self.assertTrue(denoised_1.min() >= 0)


class TestMetrics(unittest.TestCase):
    """Test metric calculations"""

    def setUp(self):
        """Set up test fixtures"""
        np.random.seed(42)
        self.img1 = (np.random.rand(64, 64, 3) * 255).astype(np.float32)
        self.img2 = self.img1 + np.random.randn(64, 64, 3).astype(np.float32) * 10

    def test_psnr_calculation(self):
        """Test PSNR calculation"""
        from denoise.utils import calculate_psnr

        # Test identical images (should give inf)
        psnr_identical = calculate_psnr(self.img1, self.img1)
        self.assertEqual(psnr_identical, float('inf'))

        # Test different images
        psnr = calculate_psnr(self.img1, self.img2)
        self.assertTrue(0 < psnr < 100)

    def test_ssim_calculation(self):
        """Test SSIM calculation"""
        from denoise.utils import calculate_ssim

        # Test identical images (should give 1.0)
        ssim_identical = calculate_ssim(self.img1, self.img1)
        self.assertAlmostEqual(ssim_identical, 1.0, places=5)

        # Test different images
        ssim = calculate_ssim(self.img1, self.img2)
        self.assertTrue(-1 <= ssim <= 1)

    def test_mae_calculation(self):
        """Test MAE calculation"""
        from denoise.utils import calculate_mae

        mae = calculate_mae(self.img1, self.img2)
        self.assertTrue(mae >= 0)

    def test_rmse_calculation(self):
        """Test RMSE calculation"""
        from denoise.utils import calculate_rmse

        rmse = calculate_rmse(self.img1, self.img2)
        self.assertTrue(rmse >= 0)

    def test_metrics_calculator(self):
        """Test MetricsCalculator class"""
        from denoise.utils import MetricsCalculator

        calculator = MetricsCalculator(data_range=255.0)
        metrics = calculator.compute_all(self.img1, self.img2)

        self.assertIn('psnr', metrics)
        self.assertIn('ssim', metrics)
        self.assertIn('mae', metrics)
        self.assertIn('rmse', metrics)


class TestIntegration(unittest.TestCase):
    """Test integration with MCTF detector"""

    def setUp(self):
        """Set up test fixtures"""
        np.random.seed(42)
        self.h, self.w = 64, 64
        self.noisy_ref = (np.random.rand(self.h, self.w, 3) * 255).astype(np.float32)
        self.noisy_cur = (np.random.rand(self.h, self.w, 3) * 255).astype(np.float32)
        self.flow = np.random.randn(self.h, self.w, 2).astype(np.float32)

    def test_integration_initialization(self):
        """Test DenoiseAndEvaluate initialization"""
        from denoise import DenoiseAndEvaluate

        pipeline = DenoiseAndEvaluate(
            denoiser_model='nafnet',
            device='cpu'
        )

        self.assertIsNotNone(pipeline.denoiser)
        self.assertIsNotNone(pipeline.artifact_detector)

    def test_process_frames(self):
        """Test frame processing"""
        from denoise import DenoiseAndEvaluate

        pipeline = DenoiseAndEvaluate(denoiser_model='nafnet', device='cpu')

        results = pipeline.process_frames(
            noisy_frames=[self.noisy_ref, self.noisy_cur]
        )

        self.assertIn('denoised_reference', results)
        self.assertIn('denoised_current', results)
        self.assertEqual(results['denoised_current'].shape, self.noisy_cur.shape)

    def test_evaluate_mctf(self):
        """Test MCTF evaluation"""
        from denoise import DenoiseAndEvaluate

        pipeline = DenoiseAndEvaluate(denoiser_model='nafnet', device='cpu')

        # Create fake MCTF result
        mctf_filtered = self.noisy_cur + np.random.randn(self.h, self.w, 3).astype(np.float32) * 5

        results = pipeline.evaluate_mctf(
            mctf_filtered=mctf_filtered,
            noisy_current=self.noisy_cur,
            noisy_reference=self.noisy_ref,
            optical_flow=self.flow,
            use_sota_as_gt=True
        )

        self.assertIn('sota_denoised', results)
        self.assertIn('mctf_vs_sota_psnr', results)
        self.assertIn('mctf_vs_sota_ssim', results)
        self.assertIn('blur_score', results)
        self.assertIn('ghost_score', results)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""

    def test_invalid_model_name(self):
        """Test invalid model name raises error"""
        from denoise import LowLightDenoiser

        with self.assertRaises(ValueError):
            LowLightDenoiser(model='invalid_model')

    def test_mismatched_shapes_metrics(self):
        """Test metrics with mismatched shapes"""
        from denoise.utils import calculate_psnr

        img1 = np.random.rand(64, 64, 3)
        img2 = np.random.rand(32, 32, 3)

        with self.assertRaises(ValueError):
            calculate_psnr(img1, img2)

    def test_empty_input(self):
        """Test handling of empty input"""
        from denoise import LowLightDenoiser

        denoiser = LowLightDenoiser(model='nafnet', device='cpu')

        # This should raise an error or handle gracefully
        with self.assertRaises((ValueError, RuntimeError)):
            denoiser.denoise(np.array([]))


def run_tests(verbosity=2):
    """Run all tests"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestModels))
    suite.addTests(loader.loadTestsFromTestCase(TestDenoiser))
    suite.addTests(loader.loadTestsFromTestCase(TestMetrics))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)

    return result


if __name__ == '__main__':
    print("=" * 70)
    print("Running SOTA Low-Light Denoiser Tests")
    print("=" * 70)

    result = run_tests(verbosity=2)

    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures:  {len(result.failures)}")
    print(f"Errors:    {len(result.errors)}")
    print(f"Skipped:   {len(result.skipped)}")

    if result.wasSuccessful():
        print("\n✓ All tests passed!")
        sys.exit(0)
    else:
        print("\n✗ Some tests failed!")
        sys.exit(1)
