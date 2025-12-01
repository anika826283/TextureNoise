"""
MCTF Artifact Detector 使用範例

展示如何使用 MCTFArtifactDetector 來偵測視訊降噪中的 artifacts
"""

import numpy as np
import matplotlib.pyplot as plt
from mctf_artifact_detector import MCTFArtifactDetector, detect_artifacts


def create_synthetic_test_data():
    """
    創建合成測試資料

    模擬一個簡單的場景：
    - 移動的方塊（產生 motion 和 disocclusion）
    - 加入 noise
    - 模擬 MCTF 後的結果（帶有 artifacts）

    返回：
        current_frame, filtered_frame, reference_frame, optical_flow
    """
    H, W = 256, 256

    # === Reference frame (frame n-1) ===
    reference = np.zeros((H, W), dtype=np.float32)
    # 在左側放一個方塊
    reference[80:120, 60:100] = 200.0
    reference[140:180, 60:100] = 150.0

    # === Current frame (frame n) ===
    current = np.zeros((H, W), dtype=np.float32)
    # 方塊向右移動 20 pixels
    current[80:120, 80:120] = 200.0
    current[140:180, 80:120] = 150.0
    # 加入 noise
    noise = np.random.normal(0, 10, (H, W))
    current_noisy = current + noise

    # === Optical flow ===
    # 從 reference 到 current 的 flow（方塊向右移動）
    optical_flow = np.zeros((H, W, 2), dtype=np.float32)
    # u (horizontal), v (vertical)
    optical_flow[80:120, 60:100, 0] = 20.0  # 向右移動 20 pixels
    optical_flow[140:180, 60:100, 0] = 20.0

    # === Filtered frame (模擬 MCTF 結果，帶有 artifacts) ===
    filtered = current.copy()

    # 1. 模擬 edge blurring：在邊界區域做 smoothing
    from scipy.ndimage import gaussian_filter
    # 在方塊邊界區域進行模糊
    edge_mask = np.zeros((H, W), dtype=np.float32)
    edge_mask[80:120, 79:82] = 1.0  # 左邊界
    edge_mask[80:120, 119:122] = 1.0  # 右邊界
    edge_mask[79:82, 80:120] = 1.0  # 上邊界
    edge_mask[119:122, 80:120] = 1.0  # 下邊界
    edge_mask[140:180, 79:82] = 1.0
    edge_mask[140:180, 119:122] = 1.0
    edge_mask[139:142, 80:120] = 1.0
    edge_mask[179:182, 80:120] = 1.0

    blurred = gaussian_filter(filtered, sigma=2.0)
    filtered = filtered * (1 - edge_mask) + blurred * edge_mask

    # 2. 模擬 ghosting：在 disocclusion 區域混入 reference 的內容
    # Disocclusion 區域：方塊原本位置的左側（新露出的區域）
    ghost_mask = np.zeros((H, W), dtype=np.float32)
    ghost_mask[80:120, 60:80] = 0.3  # 在新露出的區域混入 reference
    ghost_mask[140:180, 60:80] = 0.3

    # 將 reference 的內容混入
    filtered = filtered * (1 - ghost_mask) + reference * ghost_mask

    # 加回 noise（但程度較小，因為有 temporal filtering）
    filtered_noisy = filtered + noise * 0.3

    return current_noisy, filtered_noisy, reference, optical_flow


def visualize_results(results: dict, save_path: str = None):
    """
    視覺化偵測結果

    參數：
        results: detect() 返回的結果 dict
        save_path: 儲存圖片的路徑（optional）
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Blur artifact map
    im1 = axes[0, 0].imshow(results['blur_artifact_map'], cmap='hot')
    axes[0, 0].set_title(f"Edge Blurring Artifact\nScore: {results['blur_score']:.4f}")
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0])

    # Ghost artifact map
    im2 = axes[0, 1].imshow(results['ghost_artifact_map'], cmap='hot')
    axes[0, 1].set_title(f"Ghosting Artifact\nScore: {results['ghost_score']:.4f}")
    axes[0, 1].axis('off')
    plt.colorbar(im2, ax=axes[0, 1])

    # Combined (max of both)
    combined = np.maximum(results['blur_artifact_map'], results['ghost_artifact_map'])
    im3 = axes[0, 2].imshow(combined, cmap='hot')
    axes[0, 2].set_title("Combined Artifacts")
    axes[0, 2].axis('off')
    plt.colorbar(im3, ax=axes[0, 2])

    # Disocclusion map
    im4 = axes[1, 0].imshow(results['disocclusion_map'], cmap='viridis')
    axes[1, 0].set_title("Disocclusion Map")
    axes[1, 0].axis('off')
    plt.colorbar(im4, ax=axes[1, 0])

    # Flow boundary map
    im5 = axes[1, 1].imshow(results['flow_boundary_map'], cmap='viridis')
    axes[1, 1].set_title("Flow Boundary Map")
    axes[1, 1].axis('off')
    plt.colorbar(im5, ax=axes[1, 1])

    # Statistics
    axes[1, 2].axis('off')
    stats_text = f"""
    Artifact Detection Results:

    Edge Blurring Score: {results['blur_score']:.4f}
    Ghosting Score: {results['ghost_score']:.4f}

    Blur pixels > 0.5: {np.sum(results['blur_artifact_map'] > 0.5)}
    Ghost pixels > 0.5: {np.sum(results['ghost_artifact_map'] > 0.5)}

    Disocclusion area: {np.sum(results['disocclusion_map'] > 0) / results['disocclusion_map'].size * 100:.2f}%
    Flow boundary area: {np.sum(results['flow_boundary_map'] > 0) / results['flow_boundary_map'].size * 100:.2f}%
    """
    axes[1, 2].text(0.1, 0.5, stats_text, fontsize=12, family='monospace',
                    verticalalignment='center')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Results saved to {save_path}")

    plt.show()


def example_basic_usage():
    """
    範例 1：基本使用
    """
    print("=" * 60)
    print("範例 1：基本使用")
    print("=" * 60)

    # 創建合成測試資料
    current, filtered, reference, flow = create_synthetic_test_data()

    print(f"Frame shape: {current.shape}")
    print(f"Flow shape: {flow.shape}")

    # 使用便利函數
    results = detect_artifacts(
        current_frame=current,
        filtered_frame=filtered,
        reference_frame=reference,
        optical_flow=flow
    )

    # 顯示結果
    print(f"\nBlur artifact score: {results['blur_score']:.4f}")
    print(f"Ghost artifact score: {results['ghost_score']:.4f}")
    print(f"Blur artifact pixels (>0.5): {np.sum(results['blur_artifact_map'] > 0.5)}")
    print(f"Ghost artifact pixels (>0.5): {np.sum(results['ghost_artifact_map'] > 0.5)}")

    # 視覺化
    visualize_results(results, save_path='artifact_detection_result.png')


def example_custom_parameters():
    """
    範例 2：自訂參數
    """
    print("\n" + "=" * 60)
    print("範例 2：使用自訂參數")
    print("=" * 60)

    # 創建測試資料
    current, filtered, reference, flow = create_synthetic_test_data()

    # 創建自訂的 detector
    detector = MCTFArtifactDetector(
        blur_threshold=0.05,  # 更敏感的 blur 偵測
        ghost_threshold=0.03,  # 更敏感的 ghost 偵測
        disocclusion_threshold=0.3,  # 較低的 disocclusion 閾值
        flow_boundary_threshold=0.8,  # 較低的 flow boundary 閾值
        edge_smooth_sigma=1.5,  # 更多的平滑（對抗 noise）
        normalization_percentile=95.0  # 使用 95 百分位數
    )

    # 偵測
    results = detector.detect(current, filtered, reference, flow)

    print(f"Blur artifact score: {results['blur_score']:.4f}")
    print(f"Ghost artifact score: {results['ghost_score']:.4f}")


def example_video_sequence():
    """
    範例 3：處理視訊序列
    """
    print("\n" + "=" * 60)
    print("範例 3：處理視訊序列（模擬）")
    print("=" * 60)

    # 創建 detector（只需要創建一次）
    detector = MCTFArtifactDetector()

    # 模擬處理多個 frames
    num_frames = 10
    blur_scores = []
    ghost_scores = []

    for i in range(num_frames):
        # 這裡應該是實際的 video frames 和 optical flow
        # 為了示範，我們使用合成資料
        current, filtered, reference, flow = create_synthetic_test_data()

        # 偵測
        results = detector.detect(current, filtered, reference, flow)

        # 記錄分數
        blur_scores.append(results['blur_score'])
        ghost_scores.append(results['ghost_score'])

        print(f"Frame {i}: Blur={results['blur_score']:.4f}, "
              f"Ghost={results['ghost_score']:.4f}")

    # 計算平均分數
    avg_blur = np.mean(blur_scores)
    avg_ghost = np.mean(ghost_scores)

    print(f"\nAverage blur score: {avg_blur:.4f}")
    print(f"Average ghost score: {avg_ghost:.4f}")


def example_rgb_input():
    """
    範例 4：RGB 彩色輸入
    """
    print("\n" + "=" * 60)
    print("範例 4：RGB 彩色影像輸入")
    print("=" * 60)

    # 創建 RGB 測試資料
    current_gray, filtered_gray, reference_gray, flow = create_synthetic_test_data()

    # 轉換為 RGB（重複三個 channel）
    current_rgb = np.stack([current_gray, current_gray, current_gray], axis=-1)
    filtered_rgb = np.stack([filtered_gray, filtered_gray, filtered_gray], axis=-1)
    reference_rgb = np.stack([reference_gray, reference_gray, reference_gray], axis=-1)

    print(f"RGB frame shape: {current_rgb.shape}")

    # 使用 RGB 輸入
    results = detect_artifacts(
        current_frame=current_rgb,
        filtered_frame=filtered_rgb,
        reference_frame=reference_rgb,
        optical_flow=flow
    )

    print(f"Blur artifact score: {results['blur_score']:.4f}")
    print(f"Ghost artifact score: {results['ghost_score']:.4f}")


if __name__ == "__main__":
    # 設定 random seed 以獲得可重複的結果
    np.random.seed(42)

    # 執行所有範例
    example_basic_usage()
    example_custom_parameters()
    example_video_sequence()
    example_rgb_input()

    print("\n" + "=" * 60)
    print("所有範例執行完成！")
    print("=" * 60)
