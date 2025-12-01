"""
Hybrid Denoiser: NAFNet + Restormer

Combines the strengths of both architectures:
- NAFNet: Efficient CNN-based processing for local features and fine details
- Restormer: Transformer-based global context modeling

The hybrid approach dynamically fuses outputs from both networks
for superior denoising performance, especially in low-light scenarios.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nafnet import NAFNet, NAFBlock
from .restormer import TransformerBlock, LayerNorm


class AdaptiveFusion(nn.Module):
    """
    Adaptive Fusion Module

    Learns to dynamically weight features from NAFNet and Restormer
    based on local image characteristics.

    Args:
        dim: Feature dimension
    """

    def __init__(self, dim):
        super().__init__()

        # Spatial attention for fusion
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, 2, 1, 1, 0),
            nn.Softmax(dim=1)
        )

        # Channel attention
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim * 2, dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim * 2, 1),
            nn.Sigmoid()
        )

    def forward(self, feat_cnn, feat_transformer):
        """
        Fuse CNN and Transformer features adaptively

        Args:
            feat_cnn: Features from NAFNet (CNN branch)
            feat_transformer: Features from Restormer (Transformer branch)

        Returns:
            Fused features
        """
        # Concatenate features
        concat_feat = torch.cat([feat_cnn, feat_transformer], dim=1)

        # Channel attention
        channel_weights = self.channel_attn(concat_feat)
        concat_feat = concat_feat * channel_weights

        # Spatial attention to determine fusion weights
        fusion_weights = self.spatial_attn(concat_feat)
        w_cnn = fusion_weights[:, 0:1, :, :]
        w_transformer = fusion_weights[:, 1:2, :, :]

        # Weighted fusion
        fused = w_cnn * feat_cnn + w_transformer * feat_transformer

        return fused


class HybridDenoiser(nn.Module):
    """
    Hybrid Denoising Network combining NAFNet and Restormer

    Architecture:
    1. Shared input projection
    2. Parallel NAFNet (CNN) and Restormer (Transformer) branches
    3. Multi-scale adaptive fusion
    4. Output projection with residual learning

    Args:
        in_channels: Number of input channels (3 for RGB)
        out_channels: Number of output channels (3 for RGB)
        base_channels: Base number of channels
        nafnet_blocks: List of NAFBlock numbers for each stage
        restormer_blocks: List of TransformerBlock numbers for each stage
        fusion_method: Fusion strategy ('learnable', 'average', 'max')

    Example:
        >>> model = HybridDenoiser(in_channels=3, base_channels=32)
        >>> x = torch.randn(1, 3, 256, 256)
        >>> y = model(x)
        >>> print(y.shape)  # torch.Size([1, 3, 256, 256])
    """

    def __init__(self,
                 in_channels=3,
                 out_channels=3,
                 base_channels=32,
                 nafnet_blocks=[2, 4, 6, 2],
                 restormer_blocks=[2, 3, 3, 4],
                 restormer_heads=[1, 2, 4, 8],
                 fusion_method='learnable'):
        super().__init__()

        self.fusion_method = fusion_method

        # Input projection (shared)
        self.intro = nn.Conv2d(in_channels, base_channels, 3, 1, 1, bias=True)

        # NAFNet branch (CNN)
        self.nafnet_encoders = nn.ModuleList()
        self.nafnet_decoders = nn.ModuleList()
        self.nafnet_downs = nn.ModuleList()
        self.nafnet_ups = nn.ModuleList()

        chan = base_channels
        for num in nafnet_blocks:
            self.nafnet_encoders.append(
                nn.Sequential(*[NAFBlock(chan) for _ in range(num)])
            )
            self.nafnet_downs.append(nn.Conv2d(chan, 2 * chan, 2, 2, bias=True))
            chan *= 2

        self.nafnet_middle = nn.Sequential(*[NAFBlock(chan) for _ in range(4)])

        for num in reversed(nafnet_blocks):
            self.nafnet_ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2)
                )
            )
            chan //= 2
            self.nafnet_decoders.append(
                nn.Sequential(*[NAFBlock(chan) for _ in range(num)])
            )

        # Restormer branch (Transformer)
        self.restormer_encoders = nn.ModuleList()
        self.restormer_decoders = nn.ModuleList()
        self.restormer_downs = nn.ModuleList()
        self.restormer_ups = nn.ModuleList()

        chan = base_channels
        for i, num in enumerate(restormer_blocks):
            self.restormer_encoders.append(
                nn.Sequential(*[
                    TransformerBlock(
                        dim=chan,
                        num_heads=restormer_heads[i],
                        ffn_expansion_factor=2.66,
                        bias=False
                    ) for _ in range(num)
                ])
            )
            # Downsample
            self.restormer_downs.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan // 2, 3, 1, 1, bias=False),
                    nn.PixelUnshuffle(2)
                )
            )
            chan *= 2

        self.restormer_middle = nn.Sequential(*[
            TransformerBlock(
                dim=chan,
                num_heads=restormer_heads[-1],
                ffn_expansion_factor=2.66,
                bias=False
            ) for _ in range(4)
        ])

        for i, num in enumerate(reversed(restormer_blocks)):
            # Upsample
            self.restormer_ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 3, 1, 1, bias=False),
                    nn.PixelShuffle(2)
                )
            )
            chan //= 2
            self.restormer_decoders.append(
                nn.Sequential(*[
                    TransformerBlock(
                        dim=chan,
                        num_heads=restormer_heads[len(restormer_blocks) - 1 - i],
                        ffn_expansion_factor=2.66,
                        bias=False
                    ) for _ in range(num)
                ])
            )

        # Fusion modules at each decoder level
        if fusion_method == 'learnable':
            self.fusion_modules = nn.ModuleList([
                AdaptiveFusion(base_channels * (2 ** i))
                for i in range(len(nafnet_blocks))
            ])

        # Output projection
        self.ending = nn.Conv2d(base_channels, out_channels, 3, 1, 1, bias=True)

        # Padder size
        self.padder_size = 2 ** len(nafnet_blocks)

    def _check_image_size(self, x):
        """Pad input to be divisible by padder_size"""
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
        return x

    def forward(self, x):
        """
        Forward pass through hybrid network

        Args:
            x: Input noisy image (B, C, H, W)

        Returns:
            Denoised image (B, C, H, W)
        """
        B, C, H, W = x.shape
        inp = x

        # Pad input
        x = self._check_image_size(x)

        # Shared input projection
        x = self.intro(x)

        # Initialize both branches with same input
        x_cnn = x
        x_transformer = x

        # Encoder (parallel processing)
        enc_cnn = []
        enc_transformer = []

        for enc_cnn_block, down_cnn, enc_trans_block, down_trans in zip(
                self.nafnet_encoders, self.nafnet_downs,
                self.restormer_encoders, self.restormer_downs
        ):
            # NAFNet encoder
            x_cnn = enc_cnn_block(x_cnn)
            enc_cnn.append(x_cnn)
            x_cnn = down_cnn(x_cnn)

            # Restormer encoder
            x_transformer = enc_trans_block(x_transformer)
            enc_transformer.append(x_transformer)
            x_transformer = down_trans(x_transformer)

        # Middle (bottleneck)
        x_cnn = self.nafnet_middle(x_cnn)
        x_transformer = self.restormer_middle(x_transformer)

        # Fuse middle features
        if self.fusion_method == 'learnable':
            x = (x_cnn + x_transformer) / 2  # Simple average for middle
        elif self.fusion_method == 'average':
            x = (x_cnn + x_transformer) / 2
        else:
            x = torch.max(x_cnn, x_transformer)

        # Split back for decoder
        x_cnn = x
        x_transformer = x

        # Decoder with fusion
        for i, (dec_cnn_block, up_cnn, dec_trans_block, up_trans, enc_cnn_skip, enc_trans_skip) in enumerate(zip(
                self.nafnet_decoders, self.nafnet_ups,
                self.restormer_decoders, self.restormer_ups,
                reversed(enc_cnn), reversed(enc_transformer)
        )):
            # NAFNet decoder
            x_cnn = up_cnn(x_cnn)
            x_cnn = x_cnn + enc_cnn_skip
            x_cnn = dec_cnn_block(x_cnn)

            # Restormer decoder
            x_transformer = up_trans(x_transformer)
            x_transformer = x_transformer + enc_trans_skip
            x_transformer = dec_trans_block(x_transformer)

            # Fuse at each decoder level
            if self.fusion_method == 'learnable':
                fused = self.fusion_modules[len(self.nafnet_decoders) - 1 - i](x_cnn, x_transformer)
                x_cnn = fused
                x_transformer = fused
            elif self.fusion_method == 'average':
                fused = (x_cnn + x_transformer) / 2
                x_cnn = fused
                x_transformer = fused

        # Final output (use fused features)
        out = self.ending(x_cnn)

        # Residual learning
        out = out + inp[:, :, :out.shape[2], :out.shape[3]]

        # Remove padding
        return out[:, :, :H, :W]


def hybrid_denoiser_small():
    """Hybrid denoiser with small size (fast inference)"""
    return HybridDenoiser(
        in_channels=3,
        out_channels=3,
        base_channels=24,
        nafnet_blocks=[1, 2, 2, 1],
        restormer_blocks=[1, 2, 2, 2],
        restormer_heads=[1, 2, 4, 8],
        fusion_method='learnable'
    )


def hybrid_denoiser_base():
    """Hybrid denoiser with base size (balanced performance and speed)"""
    return HybridDenoiser(
        in_channels=3,
        out_channels=3,
        base_channels=32,
        nafnet_blocks=[2, 4, 6, 2],
        restormer_blocks=[2, 3, 3, 4],
        restormer_heads=[1, 2, 4, 8],
        fusion_method='learnable'
    )


if __name__ == '__main__':
    # Simple test
    model = hybrid_denoiser_base()
    x = torch.randn(1, 3, 256, 256)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
