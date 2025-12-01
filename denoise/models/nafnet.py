"""
NAFNet: Nonlinear Activation Free Network for Image Denoising

Paper: Simple Baselines for Image Restoration (ECCV 2022)
      https://arxiv.org/abs/2204.04676
Official repo: https://github.com/megvii-research/NAFNet

This implementation provides a clean, well-documented version of NAFNet
optimized for low-light and real-world image denoising.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNormFunction(torch.autograd.Function):
    """Custom LayerNorm with better numerical stability"""

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        N, C, H, W = x.size()
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        y = weight.view(1, C, 1, 1) * y + bias.view(1, C, 1, 1)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        eps = ctx.eps
        N, C, H, W = grad_output.size()
        y, var, weight = ctx.saved_variables
        g = grad_output * weight.view(1, C, 1, 1)
        mean_g = g.mean(dim=1, keepdim=True)
        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = 1. / torch.sqrt(var + eps) * (g - y * mean_gy - mean_g)
        return gx, (grad_output * y).sum(dim=3).sum(dim=2).sum(dim=0), grad_output.sum(dim=3).sum(dim=2).sum(dim=0), None


class LayerNorm2d(nn.Module):
    """2D Layer Normalization for image tensors (B, C, H, W)"""

    def __init__(self, channels, eps=1e-6):
        super(LayerNorm2d, self).__init__()
        self.register_parameter('weight', nn.Parameter(torch.ones(channels)))
        self.register_parameter('bias', nn.Parameter(torch.zeros(channels)))
        self.eps = eps

    def forward(self, x):
        return LayerNormFunction.apply(x, self.weight, self.bias, self.eps)


class SimpleGate(nn.Module):
    """
    Simple Gate: Split channels and use one half as gate for the other

    This replaces traditional activation functions while maintaining
    nonlinear expressiveness without explicit nonlinear activations.
    """

    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """
    NAFNet Basic Block

    Architecture:
    1. Simple Channel Attention (SCA) branch
    2. Feed-forward Network (FFN) branch
    3. No traditional activation functions (ReLU, GELU, etc.)

    Args:
        c: Number of input/output channels
        dw_expand: Expansion ratio for depthwise convolution
        ffn_expand: Expansion ratio for feed-forward network
        drop_out_rate: Dropout rate
    """

    def __init__(self, c, dw_expand=2, ffn_expand=2, drop_out_rate=0.):
        super().__init__()
        dw_channel = c * dw_expand

        # Simple Channel Attention branch
        self.conv1 = nn.Conv2d(c, dw_channel, 1, 1, 0, bias=True)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, 3, 1, 1, groups=dw_channel, bias=True)
        self.conv3 = nn.Conv2d(dw_channel // 2, c, 1, 1, 0, bias=True)

        # Simplified Channel Attention
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, 1, 1, 0, bias=True),
        )

        # Simple Gate
        self.sg = SimpleGate()

        # Feed-forward Network
        ffn_channel = c * ffn_expand
        self.conv4 = nn.Conv2d(c, ffn_channel, 1, 1, 0, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, 1, 1, 0, bias=True)

        # Layer Normalization
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        # Dropout
        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0. else nn.Identity()

        # Learnable scaling factors (initialized to zero for better training stability)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, x):
        """
        Forward pass with two branches:
        1. SCA (Simple Channel Attention) branch
        2. FFN (Feed-Forward Network) branch
        """
        inp = x

        # SCA branch
        x = self.norm1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        # FFN branch
        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)

        return y + x * self.gamma


class NAFNet(nn.Module):
    """
    NAFNet: Nonlinear Activation Free Network for Image Restoration

    A U-Net style architecture without traditional activation functions,
    using Simple Gates for nonlinear expressiveness.

    Args:
        img_channel: Number of input/output channels (3 for RGB, 1 for grayscale)
        width: Base number of channels
        enc_blks: List of block numbers for each encoder stage
        dec_blks: List of block numbers for each decoder stage
        middle_blk_num: Number of blocks in the middle (bottleneck) stage

    Example:
        >>> model = NAFNet(img_channel=3, width=64,
        ...                enc_blks=[2,2,4,8], dec_blks=[2,2,2,2],
        ...                middle_blk_num=12)
        >>> x = torch.randn(1, 3, 256, 256)
        >>> y = model(x)
        >>> print(y.shape)  # torch.Size([1, 3, 256, 256])
    """

    def __init__(self,
                 img_channel=3,
                 width=64,
                 enc_blks=[2, 2, 4, 8],
                 dec_blks=[2, 2, 2, 2],
                 middle_blk_num=12,
                 drop_out_rate=0.):
        super().__init__()

        # Input projection
        self.intro = nn.Conv2d(img_channel, width, 3, 1, 1, bias=True)

        # Output projection
        self.ending = nn.Conv2d(width, img_channel, 3, 1, 1, bias=True)

        # Encoder, decoder, and middle blocks
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        # Build encoder
        chan = width
        for num in enc_blks:
            self.encoders.append(
                nn.Sequential(*[NAFBlock(chan, drop_out_rate=drop_out_rate) for _ in range(num)])
            )
            self.downs.append(
                nn.Conv2d(chan, 2 * chan, 2, 2, bias=True)
            )
            chan *= 2

        # Build middle blocks
        self.middle_blks = nn.Sequential(
            *[NAFBlock(chan, drop_out_rate=drop_out_rate) for _ in range(middle_blk_num)]
        )

        # Build decoder
        for num in dec_blks:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, 1, bias=False),
                    nn.PixelShuffle(2)
                )
            )
            chan //= 2
            self.decoders.append(
                nn.Sequential(*[NAFBlock(chan, drop_out_rate=drop_out_rate) for _ in range(num)])
            )

        # Calculate padding size for ensuring output size matches input
        self.padder_size = 2 ** len(enc_blks)

    def forward(self, x):
        """
        Forward pass with automatic padding to ensure size compatibility

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Restored image of shape (B, C, H, W)
        """
        B, C, H, W = x.shape

        # Pad input to be divisible by padder_size
        x = self._check_image_size(x)

        # Input projection
        x = self.intro(x)

        # Encoder
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        # Middle
        x = self.middle_blks(x)

        # Decoder with skip connections
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)

        # Output projection
        x = self.ending(x)

        # Remove padding
        return x[:, :, :H, :W]

    def _check_image_size(self, x):
        """Pad input to be divisible by padder_size"""
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
        return x


def nafnet_width32():
    """NAFNet with width=32 (lightweight model)"""
    return NAFNet(img_channel=3, width=32,
                  enc_blks=[1, 1, 1, 28], dec_blks=[1, 1, 1, 1],
                  middle_blk_num=1)


def nafnet_width64():
    """NAFNet with width=64 (standard model, SIDD pretrained)"""
    return NAFNet(img_channel=3, width=64,
                  enc_blks=[2, 2, 4, 8], dec_blks=[2, 2, 2, 2],
                  middle_blk_num=12)


if __name__ == '__main__':
    # Simple test
    model = nafnet_width64()
    x = torch.randn(1, 3, 256, 256)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
