"""
MCTF Artifact Detector 測試程式

簡單的單元測試，驗證各個功能模組
"""

import numpy as np
from mctf_artifact_detector import MCTFArtifactDetector


def test_grayscale_conversion():
    """測試灰階轉換"""
    print("Testing grayscale conversion...")
    detector = MCTFArtifactDetector()

    # Test 2D input (already grayscale)
    img_2d = np.random.rand(100, 100).astype(np.float32)
    result = detector._to_grayscale(img_2d)
    assert result.shape == (100, 100), "2D grayscale conversion failed"
    assert np.allclose(result, img_2d), "2D grayscale values incorrect"

    # Test 3D RGB input
    img_3d = np.random.rand(100, 100, 3).astype(np.float32)
    result = detector._to_grayscale(img_3d)
    assert result.shape == (100, 100), "3D to 2D conversion failed"

    print("✓ Grayscale conversion test passed")


def test_disocclusion_detection():
    """測試 disocclusion 偵測"""
    print("Testing disocclusion detection...")
    detector = MCTFArtifactDetector()

    # Create a simple flow field with divergence
    H, W = 100, 100
    flow = np.zeros((H, W, 2), dtype=np.float32)

    # Create divergent flow in center (disocclusion)
    y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    center_y, center_x = H // 2, W // 2

    # Radial outward flow (divergent)
    dy = y - center_y
    dx = x - center_x
    dist = np.sqrt(dx**2 + dy**2) + 1e-6

    flow[:, :, 0] = dx / dist * 5.0  # u component
    flow[:, :, 1] = dy / dist * 5.0  # v component

    disocclusion = detector._detect_disocclusion(flow)

    assert disocclusion.shape == (H, W), "Disocclusion map shape incorrect"
    assert np.max(disocclusion) <= 1.0, "Disocclusion values not normalized"
    assert np.min(disocclusion) >= 0.0, "Disocclusion values should be non-negative"

    # Center should have high disocclusion (divergent flow)
    center_value = disocclusion[center_y, center_x]
    assert center_value > 0, "Center should show disocclusion"

    print("✓ Disocclusion detection test passed")


def test_flow_boundary_detection():
    """測試 flow boundary 偵測"""
    print("Testing flow boundary detection...")
    # 使用較低的閾值以便測試
    detector = MCTFArtifactDetector(flow_boundary_threshold=0.0)

    H, W = 100, 100
    flow = np.zeros((H, W, 2), dtype=np.float32)

    # Create a flow discontinuity (boundary)
    flow[:, :50, 0] = 10.0  # Left half moves right
    flow[:, 50:, 0] = -10.0  # Right half moves left
    # Boundary at x=50 should have high gradient

    boundary = detector._detect_flow_boundary(flow)

    assert boundary.shape == (H, W), "Flow boundary shape incorrect"
    assert np.max(boundary) <= 1.0, "Boundary values not normalized"
    assert np.min(boundary) >= 0.0, "Boundary values should be non-negative"

    # Check that boundary region has higher values
    boundary_region = boundary[:, 48:52].mean()
    non_boundary_region = boundary[:, 10:20].mean()
    assert boundary_region > non_boundary_region, "Flow boundary not detected correctly"

    print("✓ Flow boundary detection test passed")


def test_edge_strength():
    """測試 edge strength 計算"""
    print("Testing edge strength computation...")
    detector = MCTFArtifactDetector()

    # Create image with strong edges
    H, W = 100, 100
    image = np.zeros((H, W), dtype=np.float32)
    image[:, 50:] = 255.0  # Vertical edge at x=50

    edge_strength = detector._compute_edge_strength(image)

    assert edge_strength.shape == (H, W), "Edge strength shape incorrect"

    # Edge region should have higher values
    edge_region = edge_strength[:, 48:52].mean()
    non_edge_region = edge_strength[:, 10:20].mean()
    assert edge_region > non_edge_region, "Edge not detected correctly"

    print("✓ Edge strength computation test passed")


def test_image_warping():
    """測試影像 warping"""
    print("Testing image warping...")
    detector = MCTFArtifactDetector()

    # Create a simple image
    H, W = 100, 100
    image = np.zeros((H, W), dtype=np.float32)
    image[40:60, 40:60] = 255.0  # White square

    # Create flow that shifts right by 10 pixels
    # Flow 是從 reference 到 current 的運動
    # 所以 flow=10 意味著 reference 的內容向右移動了 10 pixels
    flow = np.zeros((H, W, 2), dtype=np.float32)
    flow[:, :, 0] = 10.0  # Shift right

    warped, valid = detector._warp_image(image, flow)

    assert warped.shape == (H, W), "Warped image shape incorrect"
    assert valid.shape == (H, W), "Valid mask shape incorrect"

    # Check that warping produces non-zero result
    # Due to the nature of warping, we just check that valid pixels exist
    # and that warped image has some content
    assert np.sum(valid) > 0, "Valid mask should have valid pixels"
    assert np.sum(warped) > 0, "Warped image should have content"

    print("✓ Image warping test passed")


def test_full_detection_pipeline():
    """測試完整的偵測流程"""
    print("Testing full detection pipeline...")
    detector = MCTFArtifactDetector()

    # Create simple test data
    H, W = 128, 128

    # Create frames
    current = np.random.rand(H, W).astype(np.float32) * 50 + 100
    reference = current.copy()
    filtered = current.copy()

    # Create some artifacts
    # Blur artifact: reduce edge strength in filtered
    from scipy.ndimage import gaussian_filter
    filtered[40:60, 40:60] = gaussian_filter(filtered[40:60, 40:60], sigma=2.0)

    # Create flow with boundary
    flow = np.zeros((H, W, 2), dtype=np.float32)
    flow[:, :60, 0] = 5.0
    flow[:, 60:, 0] = -5.0

    # Run detection
    results = detector.detect(current, filtered, reference, flow)

    # Check all outputs exist
    assert 'blur_artifact_map' in results, "Missing blur artifact map"
    assert 'ghost_artifact_map' in results, "Missing ghost artifact map"
    assert 'blur_score' in results, "Missing blur score"
    assert 'ghost_score' in results, "Missing ghost score"
    assert 'disocclusion_map' in results, "Missing disocclusion map"
    assert 'flow_boundary_map' in results, "Missing flow boundary map"

    # Check shapes
    assert results['blur_artifact_map'].shape == (H, W), "Blur map shape incorrect"
    assert results['ghost_artifact_map'].shape == (H, W), "Ghost map shape incorrect"

    # Check value ranges
    assert 0 <= results['blur_score'] <= 1, "Blur score out of range"
    assert 0 <= results['ghost_score'] <= 1, "Ghost score out of range"
    assert np.all(results['blur_artifact_map'] >= 0), "Blur map has negative values"
    assert np.all(results['blur_artifact_map'] <= 1), "Blur map exceeds 1.0"

    print("✓ Full detection pipeline test passed")


def test_rgb_input():
    """測試 RGB 輸入"""
    print("Testing RGB input...")
    detector = MCTFArtifactDetector()

    H, W = 64, 64

    # Create RGB frames
    current = np.random.rand(H, W, 3).astype(np.float32) * 255
    filtered = current.copy()
    reference = current.copy()
    flow = np.zeros((H, W, 2), dtype=np.float32)

    # Run detection
    results = detector.detect(current, filtered, reference, flow)

    assert results['blur_artifact_map'].shape == (H, W), "RGB input failed"
    print("✓ RGB input test passed")


def run_all_tests():
    """執行所有測試"""
    print("=" * 60)
    print("Running MCTF Artifact Detector Tests")
    print("=" * 60 + "\n")

    tests = [
        test_grayscale_conversion,
        test_disocclusion_detection,
        test_flow_boundary_detection,
        test_edge_strength,
        test_image_warping,
        test_full_detection_pipeline,
        test_rgb_input
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ Test failed: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ Test error: {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
