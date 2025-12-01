# TextureNoise: MCTF Artifact Detection & SOTA Low-Light Denoising

## 概述

TextureNoise 是一個視訊降噪品質評估與生成工具套件，包含兩個主要模組：

### 1. MCTF Artifact Detector

MCTF (Motion Compensated Temporal Filter) Artifact Detector 能夠自動偵測和量化單向 temporal filter 處理後產生的兩種主要 artifacts：

- **Edge Blurring（邊緣模糊）**：物體邊界因 optical flow 不準確導致 blending 時邊緣變糊
- **Ghosting（鬼影）**：前一幀的內容錯誤滲入當前幀，尤其在 disocclusion 區域

### 2. SOTA Low-Light Denoising Module（新增）

提供最先進的低光/夜景去噪方法，可作為 MCTF artifact detection 的 groundtruth generator。支援多種 SOTA 模型：

- **NAFNet**：快速 CNN-based 去噪器（ECCV 2022）
- **Restormer**：Transformer-based 去噪器（CVPR 2022）
- **Hybrid**：結合 NAFNet 和 Restormer 的混合架構（最佳品質）

## 特點

### MCTF Artifact Detector
- ✅ **自動偵測**：無需手動標註，自動識別 artifacts
- ✅ **量化評估**：提供 pixel-wise artifact maps 和整體 scores
- ✅ **多種演算法**：包含 disocclusion detection、flow boundary detection、edge strength analysis
- ✅ **彈性參數**：所有閾值和參數可自訂調整
- ✅ **支援彩色**：同時支援灰階和 RGB 影像
- ✅ **完整文件**：包含詳細註解、使用範例和測試程式

### SOTA Low-Light Denoising
- ✅ **多模型支援**：NAFNet、Restormer、Hybrid 三種 SOTA 架構
- ✅ **統一介面**：簡單易用的 API，自動處理不同輸入格式
- ✅ **高效推理**：支援 tile-based inference 處理大圖，支援 AMP 加速
- ✅ **整合評估**：與 MCTF detector 無縫整合，可評估 MCTF 方法相對於 SOTA 的差距
- ✅ **完整 Metrics**：內建 PSNR、SSIM、MAE、RMSE 等評估指標
- ✅ **易於擴展**：模組化設計，易於添加新模型

## 安裝

### 依賴套件

```bash
pip install -r requirements.txt
```

需要的套件：
- numpy >= 1.20.0
- scipy >= 1.7.0
- matplotlib >= 3.3.0
- **新增（去噪模組）**：
  - torch >= 2.0.0
  - torchvision >= 0.15.0
  - opencv-python >= 4.5.0
  - einops >= 0.6.0
  - tqdm >= 4.60.0

## 快速開始

---

## Part 1: SOTA Low-Light Denoising（新增模組）

### 基本使用：去噪單張圖片

```python
from denoise import LowLightDenoiser

# 初始化去噪器（推薦使用 hybrid 模型獲得最佳效果）
denoiser = LowLightDenoiser(model='hybrid', device='cuda')

# 選項：載入預訓練權重（如果有）
# denoiser.load_weights('path/to/checkpoint.pth')

# 去噪
import cv2
noisy_image = cv2.imread('noisy_image.png')
denoised_image = denoiser.denoise(noisy_image)
cv2.imwrite('denoised.png', denoised_image)
```

### 批次處理：生成 Groundtruth

使用提供的腳本批次處理整個資料夾：

```bash
python scripts/generate_groundtruth.py \
    --input_dir ./noisy_frames \
    --output_dir ./denoised_groundtruth \
    --model hybrid \
    --device cuda
```

### 與 MCTF Detector 整合使用

```python
from denoise import DenoiseAndEvaluate

# 初始化整合 pipeline
pipeline = DenoiseAndEvaluate(denoiser_model='hybrid', device='cuda')

# 評估 MCTF 方法相對於 SOTA 的表現
results = pipeline.evaluate_mctf(
    mctf_filtered=your_mctf_result,
    noisy_current=frame_n,
    noisy_reference=frame_n_minus_1,
    optical_flow=flow
)

# 查看結果
print(f"MCTF vs SOTA PSNR: {results['mctf_vs_sota_psnr']:.2f} dB")
print(f"MCTF vs SOTA SSIM: {results['mctf_vs_sota_ssim']:.4f}")
print(f"Edge blur artifact: {results['blur_score']:.4f}")
print(f"Ghosting artifact: {results['ghost_score']:.4f}")
```

### 支援的模型比較

| 模型 | 類型 | 特點 | 推薦場景 | 參數量 |
|------|------|------|----------|--------|
| NAFNet | CNN | 快速、細節保留好 | 即時處理、資源受限 | ~17M |
| Restormer | Transformer | 全局建模強、去噪徹底 | 複雜噪聲、高品質要求 | ~26M |
| Hybrid | CNN+Transformer | 最佳效果、兼具兩者優勢 | 追求最佳品質 | ~35M |

---

## Part 2: MCTF Artifact Detector

### 基本使用

```python
from mctf_artifact_detector import detect_artifacts
import numpy as np

# 準備輸入資料
current_frame = ...   # shape (H, W) 或 (H, W, C)
filtered_frame = ...  # MCTF 處理後的 frame
reference_frame = ... # 前一幀 (frame n-1)
optical_flow = ...    # shape (H, W, 2)，從 n-1 到 n 的 flow

# 偵測 artifacts
results = detect_artifacts(
    current_frame=current_frame,
    filtered_frame=filtered_frame,
    reference_frame=reference_frame,
    optical_flow=optical_flow
)

# 查看結果
print(f"Edge blurring score: {results['blur_score']:.4f}")
print(f"Ghosting score: {results['ghost_score']:.4f}")

# 取得 artifact maps
blur_map = results['blur_artifact_map']    # (H, W), 值在 0-1
ghost_map = results['ghost_artifact_map']  # (H, W), 值在 0-1
```

### 自訂參數

```python
from mctf_artifact_detector import MCTFArtifactDetector

# 創建自訂 detector
detector = MCTFArtifactDetector(
    blur_threshold=0.1,           # Edge blurring 閾值
    ghost_threshold=0.05,          # Ghosting 閾值
    disocclusion_threshold=0.5,    # Disocclusion 判定閾值
    flow_boundary_threshold=1.0,   # Flow boundary 閾值
    edge_smooth_sigma=1.0,         # Edge detection 平滑係數
    normalization_percentile=99.0  # Normalization 百分位數
)

# 執行偵測
results = detector.detect(current_frame, filtered_frame, reference_frame, optical_flow)
```

## 演算法說明

### 1. Disocclusion Detection

使用 **flow divergence** 偵測新露出的區域：

```
div(flow) = ∂u/∂x + ∂v/∂y
```

正值的 divergence 表示 flow 向外擴散，代表 disocclusion（物體移動後露出的背景）。

### 2. Flow Boundary Detection

計算 optical flow 的 gradient magnitude：

```
flow_grad = sqrt((∂u/∂x)² + (∂u/∂y)² + (∂v/∂x)² + (∂v/∂y)²)
```

高 gradient 區域表示 flow 變化劇烈，通常對應物體邊界。

### 3. Edge Blurring Detection

- 計算原始和濾波後的 edge strength（使用 Sobel operator）
- 在 flow boundary 區域比較 edge strength
- Edge strength 下降 = blur artifact

```
blur_score = flow_boundary_map * max(0, edge_original - edge_filtered)
```

### 4. Ghosting Detection

- Warp reference frame 到 current frame 座標系
- 計算三者的差異：

```
ghost_score = |filtered - current| * |warped_ref - current| * disocclusion_map
```

邏輯：
- `filtered - current`：偵測濾波造成的改變
- `warped_ref - current`：確認改變來自 reference
- `disocclusion_map`：在高風險區域加權

## 輸入輸出格式

### 輸入

| 參數 | 型態 | 說明 |
|------|------|------|
| `current_frame` | `np.ndarray` | 原始 noisy frame n，shape `(H, W)` 或 `(H, W, C)` |
| `filtered_frame` | `np.ndarray` | MCTF 處理後的 frame，同 shape |
| `reference_frame` | `np.ndarray` | Frame n-1，同 shape |
| `optical_flow` | `np.ndarray` | 從 n-1 到 n 的 flow，shape `(H, W, 2)`，`[:,:,0]` 為 u（水平），`[:,:,1]` 為 v（垂直） |

### 輸出

返回 `dict` 包含：

| Key | 型態 | 說明 |
|-----|------|------|
| `blur_artifact_map` | `np.ndarray (H, W)` | Edge blurring 的嚴重程度，0-1 之間 |
| `ghost_artifact_map` | `np.ndarray (H, W)` | Ghosting 的嚴重程度，0-1 之間 |
| `blur_score` | `float` | 整體 edge blurring 分數（平均值），0-1 之間 |
| `ghost_score` | `float` | 整體 ghosting 分數（平均值），0-1 之間 |
| `disocclusion_map` | `np.ndarray (H, W)` | Disocclusion 偵測結果 |
| `flow_boundary_map` | `np.ndarray (H, W)` | Flow boundary 偵測結果 |

## 使用範例

執行範例程式：

```bash
python example_usage.py
```

範例程式包含：
1. 基本使用方法
2. 自訂參數設定
3. 處理視訊序列
4. RGB 彩色影像輸入

執行後會產生視覺化結果圖片 `artifact_detection_result.png`。

## 測試

執行測試程式驗證功能：

```bash
python test_mctf_detector.py
```

測試涵蓋：
- 灰階轉換
- Disocclusion 偵測
- Flow boundary 偵測
- Edge strength 計算
- 影像 warping
- 完整偵測流程
- RGB 輸入處理

## 檔案結構

```
TextureNoise/
├── mctf_artifact_detector.py  # MCTF artifact detector 主要實作
├── example_usage.py            # MCTF 使用範例
├── test_mctf_detector.py       # MCTF 單元測試
│
├── denoise/                    # SOTA 去噪模組（新增）
│   ├── __init__.py            # 模組介面
│   ├── denoiser.py            # 統一去噪器介面
│   ├── integration.py         # 與 MCTF detector 整合
│   ├── models/                # 模型架構
│   │   ├── nafnet.py         # NAFNet 實作
│   │   ├── restormer.py      # Restormer 實作
│   │   └── hybrid.py         # Hybrid 架構
│   └── utils/                 # 工具函數
│       └── metrics.py        # PSNR、SSIM 等 metrics
│
├── scripts/                    # 實用腳本（新增）
│   └── generate_groundtruth.py  # 批次生成去噪 groundtruth
│
├── pretrained/                 # 預訓練權重目錄（新增）
│   └── .gitkeep
│
├── test_denoiser.py           # 去噪模組測試（新增）
├── requirements.txt           # 依賴套件（已更新）
└── README.md                  # 說明文件
```

## 參數調整建議

根據不同的使用場景，可能需要調整參數：

### 對於高 noise 的影像
```python
detector = MCTFArtifactDetector(
    edge_smooth_sigma=2.0,  # 增加平滑以對抗 noise
)
```

### 更敏感的偵測
```python
detector = MCTFArtifactDetector(
    blur_threshold=0.05,    # 降低閾值
    ghost_threshold=0.03,   # 降低閾值
)
```

### 處理快速運動
```python
detector = MCTFArtifactDetector(
    disocclusion_threshold=0.3,    # 降低閾值以偵測更多 disocclusion
    flow_boundary_threshold=0.5,   # 降低閾值以偵測更多 flow boundary
)
```

## 技術細節

### Edge Detection
使用 Sobel operator 搭配 Gaussian smoothing，以在有 noise 的情況下穩定地偵測邊緣。

### Image Warping
使用 bilinear interpolation 進行 flow-based warping，並提供 valid mask 標示有效像素。

### Normalization
使用百分位數（預設 99%）而非最大值進行 normalization，避免 outlier 影響。

## 預訓練權重

### NAFNet
- **SIDD 預訓練**：[NAFNet-SIDD-width64.pth](https://github.com/megvii-research/NAFNet/releases)
- **官方 repo**：https://github.com/megvii-research/NAFNet

### Restormer
- **Real Denoising 預訓練**：[real_denoising.pth](https://github.com/swz30/Restormer/releases)
- **官方 repo**：https://github.com/swz30/Restormer

### 使用預訓練權重

```python
from denoise import LowLightDenoiser

denoiser = LowLightDenoiser(model='nafnet', device='cuda')
denoiser.load_weights('./pretrained/NAFNet-SIDD-width64.pth')
denoised = denoiser.denoise(noisy_image)
```

**注意**：目前預訓練權重需要手動下載。未來版本會支援自動下載。

## 限制與未來改進

### MCTF Artifact Detector
**目前限制：**
- 僅支援單向 temporal filter（使用前一幀）
- 假設 optical flow 已計算完成
- 未處理 occlusion（只處理 disocclusion）

**未來改進方向：**
- 支援雙向 temporal filter
- 整合 optical flow 計算
- 加入 occlusion 處理
- 提供預訓練的閾值參數
- 支援多尺度分析

### SOTA Denoising Module
**目前限制：**
- 預訓練權重需手動下載
- 未包含訓練腳本（僅支援推理）
- Hybrid 模型尚無官方預訓練權重

**未來改進方向：**
- 自動下載預訓練權重
- 提供訓練腳本和資料處理 pipeline
- 在 SID/ELD 低光資料集上 fine-tune
- 支援更多 SOTA 模型（如 MambaIR）
- 視訊去噪專用優化版本

## 授權

MIT License

## 貢獻

歡迎提交 issues 和 pull requests！

## 參考文獻

### SOTA Denoising Models

**NAFNet** (ECCV 2022):
```bibtex
@inproceedings{chen2022nafnet,
  title={Simple Baselines for Image Restoration},
  author={Chen, Liangyu and Chu, Xiaojie and Zhang, Xiangyu and Sun, Jian},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2022}
}
```

**Restormer** (CVPR 2022):
```bibtex
@inproceedings{zamir2022restormer,
  title={Restormer: Efficient Transformer for High-Resolution Image Restoration},
  author={Zamir, Syed Waqas and Arora, Aditya and Gupta, Salman and Khan, Fahad Shahbaz and Sun, Jian and Shao, Ling and others},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2022}
}
```

## 引用

如果這個工具對您的研究有幫助，請引用本專案。