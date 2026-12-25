"""Residual single-scale deformable attention for YOLO feature maps."""

from __future__ import annotations

import torch
from torch import nn

from ultralytics.nn.modules.transformer import MSDeformAttn


class RDA(nn.Module):
    """Apply deformable self-attention and an FFN while preserving BCHW shape."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 8,
        num_points: int = 4,
        mlp_ratio: int = 4,
        init_scale: float = 1e-3,
    ) -> None:
        """Initialize one single-scale deformable attention block.

        Args:
            channels: Input and output feature channels.
            num_heads: Number of deformable attention heads.
            num_points: Sampling points per attention head.
            mlp_ratio: Expansion ratio in the feed-forward network.
            init_scale: Initial residual branch scale for stable pretrained fine-tuning.
        """
        super().__init__()
        if channels <= 0 or num_heads <= 0 or channels % num_heads:
            raise ValueError(f"channels={channels} must be positive and divisible by num_heads={num_heads}")
        if num_points <= 0 or mlp_ratio <= 0:
            raise ValueError("num_points and mlp_ratio must be positive")
        if init_scale < 0:
            raise ValueError("init_scale must be non-negative")

        self.channels = channels
        self.num_heads = num_heads
        self.num_points = num_points
        self.norm1 = nn.LayerNorm(channels)
        self.attn = MSDeformAttn(channels, n_levels=1, n_heads=num_heads, n_points=num_points)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * mlp_ratio),
            nn.GELU(),
            nn.Linear(channels * mlp_ratio, channels),
        )
        self.gamma_attn = nn.Parameter(torch.full((channels,), init_scale))
        self.gamma_mlp = nn.Parameter(torch.full((channels,), init_scale))

    @staticmethod
    def _reference_points(height: int, width: int, batch: int, device: torch.device) -> torch.Tensor:
        """Return pixel-center coordinates in the normalized [0, 1] image frame."""
        y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
        x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        points = torch.stack((grid_x, grid_y), dim=-1).reshape(1, height * width, 1, 2)
        return points.expand(batch, -1, -1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Enhance a BCHW feature map and return the same shape."""
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"Expected input with shape (B, {self.channels}, H, W), got {tuple(x.shape)}")

        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        reference_points = self._reference_points(height, width, batch, x.device)
        normalized = self.norm1(tokens)
        attended = self.attn(normalized, reference_points, normalized, [(height, width)])
        tokens = tokens + self.gamma_attn * attended
        tokens = tokens + self.gamma_mlp * self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width).contiguous()
