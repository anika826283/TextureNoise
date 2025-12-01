"""
MCTF (Motion Compensated Temporal Filter) Artifact Detector

用於檢測視訊降噪處理中的兩種主要 artifacts：
1. Edge Blurring（邊緣模糊）：物體邊界因 optical flow 不準確導致 blending 時邊緣變糊
2. Ghosting（鬼影）：前一幀的內容錯誤滲入當前幀，尤其在 disocclusion 區域

Author: TextureNoise Project
"""

import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from typing import Tuple, Optional, Dict
import warnings


class MCTFArtifactDetector:
    """
    MCTF Artifact 偵測器

    偵測單向 temporal filter 產生的 edge blurring 和 ghosting artifacts
    """

    def __init__(
        self,
        blur_threshold: float = 0.1,
        ghost_threshold: float = 0.05,
        disocclusion_threshold: float = 0.5,
        flow_boundary_threshold: float = 1.0,
        edge_smooth_sigma: float = 1.0,
        normalization_percentile: float = 99.0
    ):
        """
        參數：
            blur_threshold: Edge blurring 偵測的閾值
            ghost_threshold: Ghosting 偵測的閾值
            disocclusion_threshold: Disocclusion 判定的閾值（flow divergence）
            flow_boundary_threshold: Flow boundary 判定的閾值
            edge_smooth_sigma: Edge detection 前的平滑係數（對抗 noise）
            normalization_percentile: 輸出 normalization 使用的百分位數
        """
        self.blur_threshold = blur_threshold
        self.ghost_threshold = ghost_threshold
        self.disocclusion_threshold = disocclusion_threshold
        self.flow_boundary_threshold = flow_boundary_threshold
        self.edge_smooth_sigma = edge_smooth_sigma
        self.normalization_percentile = normalization_percentile

    def detect(
        self,
        current_frame: np.ndarray,
        filtered_frame: np.ndarray,
        reference_frame: np.ndarray,
        optical_flow: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        偵測 MCTF artifacts

        參數：
            current_frame: 原始 noisy frame n, shape (H, W) 或 (H, W, C)
            filtered_frame: 經過 MCTF 後的結果, 同 shape
            reference_frame: frame n-1, 同 shape
            optical_flow: 從 frame n-1 到 frame n 的 flow, shape (H, W, 2) as (u, v)

        返回：
            dict 包含：
                - blur_artifact_map: 邊緣模糊 map (H, W)，值在 0-1
                - ghost_artifact_map: 鬼影 map (H, W)，值在 0-1
                - blur_score: 整體邊緣模糊分數（平均值）
                - ghost_score: 整體鬼影分數（平均值）
                - disocclusion_map: Disocclusion 偵測結果 (H, W)
                - flow_boundary_map: Flow boundary 偵測結果 (H, W)
        """
        # 確保輸入格式正確
        current_gray = self._to_grayscale(current_frame)
        filtered_gray = self._to_grayscale(filtered_frame)
        reference_gray = self._to_grayscale(reference_frame)

        # 1. Disocclusion Detection
        disocclusion_map = self._detect_disocclusion(optical_flow)

        # 2. Flow Boundary Detection
        flow_boundary_map = self._detect_flow_boundary(optical_flow)

        # 3. Edge Blurring Detection
        blur_artifact_map = self._detect_edge_blurring(
            current_gray, filtered_gray, flow_boundary_map
        )

        # 4. Ghost Detection
        ghost_artifact_map = self._detect_ghosting(
            current_gray, filtered_gray, reference_gray,
            optical_flow, disocclusion_map
        )

        # 計算整體分數
        blur_score = float(np.mean(blur_artifact_map))
        ghost_score = float(np.mean(ghost_artifact_map))

        return {
            'blur_artifact_map': blur_artifact_map,
            'ghost_artifact_map': ghost_artifact_map,
            'blur_score': blur_score,
            'ghost_score': ghost_score,
            'disocclusion_map': disocclusion_map,
            'flow_boundary_map': flow_boundary_map
        }

    def _to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        將影像轉換為灰階（如果需要）

        參數：
            image: (H, W) 或 (H, W, C) 的影像

        返回：
            (H, W) 的灰階影像
        """
        if image.ndim == 2:
            return image.astype(np.float32)
        elif image.ndim == 3:
            # 使用標準的 RGB to grayscale 權重
            if image.shape[2] == 3:
                return (0.299 * image[:, :, 0] +
                       0.587 * image[:, :, 1] +
                       0.114 * image[:, :, 2]).astype(np.float32)
            elif image.shape[2] == 1:
                return image[:, :, 0].astype(np.float32)
        raise ValueError(f"Unsupported image shape: {image.shape}")

    def _detect_disocclusion(self, optical_flow: np.ndarray) -> np.ndarray:
        """
        偵測 disocclusion 區域（新出現的區域）

        使用 flow divergence: div(flow) = ∂u/∂x + ∂v/∂y
        正值的 divergence 表示 flow 向外擴散，代表 disocclusion

        參數：
            optical_flow: (H, W, 2) 的 flow field, [:, :, 0] = u, [:, :, 1] = v

        返回：
            (H, W) 的 disocclusion map，值在 0-1
        """
        u = optical_flow[:, :, 0]
        v = optical_flow[:, :, 1]

        # 計算偏導數
        du_dx = np.gradient(u, axis=1)
        dv_dy = np.gradient(v, axis=0)

        # Flow divergence
        divergence = du_dx + dv_dy

        # Disocclusion 對應正的 divergence（flow 向外擴散）
        disocclusion = np.maximum(0, divergence)

        # Normalize to 0-1
        disocclusion = self._normalize_map(disocclusion)

        # 應用閾值
        disocclusion = np.where(
            disocclusion > self.disocclusion_threshold,
            disocclusion,
            0
        )

        return disocclusion

    def _detect_flow_boundary(self, optical_flow: np.ndarray) -> np.ndarray:
        """
        偵測 flow boundary（flow 變化劇烈的區域）

        計算 flow 的 gradient magnitude:
        flow_grad = sqrt((∂u/∂x)² + (∂u/∂y)² + (∂v/∂x)² + (∂v/∂y)²)

        參數：
            optical_flow: (H, W, 2) 的 flow field

        返回：
            (H, W) 的 flow boundary map，值在 0-1
        """
        u = optical_flow[:, :, 0]
        v = optical_flow[:, :, 1]

        # 計算 u 的 gradients
        du_dx = np.gradient(u, axis=1)
        du_dy = np.gradient(u, axis=0)

        # 計算 v 的 gradients
        dv_dx = np.gradient(v, axis=1)
        dv_dy = np.gradient(v, axis=0)

        # Flow gradient magnitude
        flow_grad = np.sqrt(du_dx**2 + du_dy**2 + dv_dx**2 + dv_dy**2)

        # Normalize to 0-1
        flow_grad = self._normalize_map(flow_grad)

        # 應用閾值
        flow_boundary = np.where(
            flow_grad > self.flow_boundary_threshold,
            flow_grad,
            0
        )

        return flow_boundary

    def _compute_edge_strength(self, image: np.ndarray) -> np.ndarray:
        """
        計算影像的 edge strength

        使用 Sobel operator 計算 gradient magnitude
        在計算前先進行 Gaussian smoothing 以對抗 noise

        參數：
            image: (H, W) 的灰階影像

        返回：
            (H, W) 的 edge strength map
        """
        # 平滑處理以減少 noise 影響
        if self.edge_smooth_sigma > 0:
            smoothed = gaussian_filter(image, sigma=self.edge_smooth_sigma)
        else:
            smoothed = image

        # 使用 Sobel operator
        grad_x = sobel(smoothed, axis=1)
        grad_y = sobel(smoothed, axis=0)

        # Gradient magnitude
        edge_strength = np.sqrt(grad_x**2 + grad_y**2)

        return edge_strength

    def _detect_edge_blurring(
        self,
        current_frame: np.ndarray,
        filtered_frame: np.ndarray,
        flow_boundary_map: np.ndarray
    ) -> np.ndarray:
        """
        偵測 edge blurring artifact

        在 flow boundary 區域，比較原始和濾波後的 edge strength
        如果 edge strength 明顯下降，判定為 blur artifact

        參數：
            current_frame: (H, W) 原始 frame
            filtered_frame: (H, W) 濾波後的 frame
            flow_boundary_map: (H, W) flow boundary map

        返回：
            (H, W) 的 blur artifact map，值在 0-1
        """
        # 計算兩個 frame 的 edge strength
        edge_original = self._compute_edge_strength(current_frame)
        edge_filtered = self._compute_edge_strength(filtered_frame)

        # Edge strength 的下降量（只考慮下降的情況）
        edge_loss = np.maximum(0, edge_original - edge_filtered)

        # Normalize edge loss
        edge_loss = self._normalize_map(edge_loss)

        # 只在 flow boundary 區域計算 blur artifact
        # 邏輯：blur 發生在物體邊界（flow boundary）
        blur_artifact = flow_boundary_map * edge_loss

        # 應用閾值
        blur_artifact = np.where(
            blur_artifact > self.blur_threshold,
            blur_artifact,
            0
        )

        return blur_artifact

    def _warp_image(
        self,
        image: np.ndarray,
        optical_flow: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用 optical flow 將 reference image warp 到 current frame 座標系

        參數：
            image: (H, W) 要 warp 的影像（通常是 reference frame）
            optical_flow: (H, W, 2) flow field，從 reference 到 current

        返回：
            warped_image: (H, W) warp 後的影像
            valid_mask: (H, W) 有效像素的 mask（1 = 有效，0 = 無效）
        """
        H, W = image.shape

        # 建立目標座標網格
        y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')

        # 計算 source 座標（當前位置 - flow）
        # Flow 是從 reference 到 current，所以要反向
        src_x = x - optical_flow[:, :, 0]
        src_y = y - optical_flow[:, :, 1]

        # 檢查有效範圍
        valid_mask = (
            (src_x >= 0) & (src_x < W - 1) &
            (src_y >= 0) & (src_y < H - 1)
        ).astype(np.float32)

        # Bilinear interpolation
        src_x = np.clip(src_x, 0, W - 1)
        src_y = np.clip(src_y, 0, H - 1)

        x0 = np.floor(src_x).astype(np.int32)
        x1 = np.minimum(x0 + 1, W - 1)
        y0 = np.floor(src_y).astype(np.int32)
        y1 = np.minimum(y0 + 1, H - 1)

        # 計算插值權重
        wx = src_x - x0
        wy = src_y - y0

        # Bilinear interpolation
        warped = (
            image[y0, x0] * (1 - wx) * (1 - wy) +
            image[y0, x1] * wx * (1 - wy) +
            image[y1, x0] * (1 - wx) * wy +
            image[y1, x1] * wx * wy
        )

        return warped, valid_mask

    def _detect_ghosting(
        self,
        current_frame: np.ndarray,
        filtered_frame: np.ndarray,
        reference_frame: np.ndarray,
        optical_flow: np.ndarray,
        disocclusion_map: np.ndarray
    ) -> np.ndarray:
        """
        偵測 ghosting artifact

        Ghosting 發生在：
        1. Filtered frame 與 current frame 有差異
        2. 這個差異來自 reference frame（warped）
        3. 發生在 disocclusion 區域（高風險區）

        參數：
            current_frame: (H, W) 當前 frame
            filtered_frame: (H, W) 濾波後的 frame
            reference_frame: (H, W) reference frame
            optical_flow: (H, W, 2) flow field
            disocclusion_map: (H, W) disocclusion map

        返回：
            (H, W) 的 ghost artifact map，值在 0-1
        """
        # Warp reference frame 到 current frame 座標
        warped_ref, valid_mask = self._warp_image(reference_frame, optical_flow)

        # 計算差異
        # diff1: filtered 跟 current 的差異（artifact 的表現）
        diff_filtered_current = np.abs(filtered_frame - current_frame)

        # diff2: warped reference 跟 current 的差異（判斷是否來自 reference）
        diff_warped_current = np.abs(warped_ref - current_frame)

        # Ghost score 的邏輯：
        # - filtered 跟 current 不同（有改變）
        # - warped_ref 跟 current 也不同（reference 內容不屬於這裡）
        # - 在 disocclusion 區域（高風險）
        # - 在有效的 warp 區域
        ghost_score = (
            diff_filtered_current *
            diff_warped_current *
            disocclusion_map *
            valid_mask
        )

        # Normalize to 0-1
        ghost_artifact = self._normalize_map(ghost_score)

        # 應用閾值
        ghost_artifact = np.where(
            ghost_artifact > self.ghost_threshold,
            ghost_artifact,
            0
        )

        return ghost_artifact

    def _normalize_map(self, map_array: np.ndarray) -> np.ndarray:
        """
        將 map 正規化到 0-1 範圍

        使用百分位數而非最大值，以避免 outlier 的影響

        參數：
            map_array: 要正規化的 array

        返回：
            正規化後的 array，值在 0-1
        """
        if np.max(map_array) == 0:
            return map_array

        # 使用百分位數進行 normalization
        max_val = np.percentile(map_array, self.normalization_percentile)

        if max_val > 0:
            normalized = map_array / max_val
            normalized = np.clip(normalized, 0, 1)
        else:
            normalized = map_array

        return normalized


def create_default_detector() -> MCTFArtifactDetector:
    """
    創建一個使用預設參數的 detector

    返回：
        MCTFArtifactDetector 實例
    """
    return MCTFArtifactDetector()


def detect_artifacts(
    current_frame: np.ndarray,
    filtered_frame: np.ndarray,
    reference_frame: np.ndarray,
    optical_flow: np.ndarray,
    **kwargs
) -> Dict[str, np.ndarray]:
    """
    便利函數：使用預設參數偵測 artifacts

    參數：
        current_frame: 當前 frame
        filtered_frame: 濾波後的 frame
        reference_frame: reference frame
        optical_flow: optical flow
        **kwargs: 傳遞給 MCTFArtifactDetector 的額外參數

    返回：
        包含 artifact maps 和 scores 的 dict
    """
    detector = MCTFArtifactDetector(**kwargs)
    return detector.detect(current_frame, filtered_frame, reference_frame, optical_flow)
