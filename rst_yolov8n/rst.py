"""Residual two-block Swin Transformer for YOLO feature maps."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    batch, height, width, channels = x.shape
    return (
        x.view(batch, height // window_size, window_size, width // window_size, window_size, channels)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(-1, window_size * window_size, channels)
    )


def _window_reverse(windows: torch.Tensor, window_size: int, height: int, width: int, batch: int) -> torch.Tensor:
    channels = windows.shape[-1]
    return (
        windows.view(batch, height // window_size, width // window_size, window_size, window_size, channels)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, height, width, channels)
    )


class WindowAttention(nn.Module):
    def __init__(self, channels: int, window_size: int, num_heads: int, shift_size: int = 0):
        super().__init__()
        if channels % num_heads:
            raise ValueError(f"channels={channels} must be divisible by num_heads={num_heads}")
        self.channels = channels
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.shift_size = shift_size
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(channels, channels * 3, bias=True)
        self.proj = nn.Linear(channels, channels)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )

        coords = torch.stack(torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij"))
        coords = coords.flatten(1)
        relative = coords[:, :, None] - coords[:, None, :]
        relative = relative.permute(1, 2, 0).contiguous()
        relative[:, :, 0] += window_size - 1
        relative[:, :, 1] += window_size - 1
        relative[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative.sum(-1), persistent=False)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def _shift_mask(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        if not self.shift_size:
            return torch.zeros((1, height, width, 1), device=device, dtype=torch.int64)

        labels = torch.zeros((1, height, width, 1), device=device, dtype=torch.int64)
        h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        w_slices = h_slices
        label = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                labels[:, h_slice, w_slice, :] = label
                label += 1
        return labels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, original_height, original_width, channels = x.shape
        pad_h = (-original_height) % self.window_size
        pad_w = (-original_width) % self.window_size
        if pad_h or pad_w:
            x = F.pad(x.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h)).permute(0, 2, 3, 1).contiguous()

        height, width = x.shape[1:3]
        valid = torch.ones((batch, height, width, 1), device=x.device, dtype=torch.bool)
        if pad_h or pad_w:
            valid[:, original_height:, :, :] = False
            valid[:, :, original_width:, :] = False

        shift = self.shift_size
        if height <= self.window_size or width <= self.window_size:
            shift = 0
        labels = self._shift_mask(height, width, x.device)
        if shift:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
            valid = torch.roll(valid, shifts=(-shift, -shift), dims=(1, 2))
            labels = torch.roll(labels, shifts=(-shift, -shift), dims=(1, 2))

        windows = _window_partition(x, self.window_size)
        valid_windows = _window_partition(valid, self.window_size).squeeze(-1)
        label_windows = _window_partition(labels, self.window_size).squeeze(-1)
        label_windows = label_windows.expand(batch, -1, -1).reshape(-1, self.window_size**2)
        qkv = self.qkv(windows).reshape(-1, self.window_size**2, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Keep logits and softmax in FP32 under AMP, then return attention weights to the value dtype.
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = (q.float() * self.scale) @ k.float().transpose(-2, -1)
            bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
            bias = bias.view(self.window_size**2, self.window_size**2, self.num_heads).permute(2, 0, 1)
            logits = logits + bias.float().unsqueeze(0)

            boundary = label_windows[:, :, None] != label_windows[:, None, :]
            invalid_key = ~valid_windows[:, None, :]
            valid_query = valid_windows[:, :, None]
            blocked = (boundary | invalid_key) & valid_query
            logits = logits.masked_fill(blocked.unsqueeze(1), torch.finfo(logits.dtype).min)
            attention = logits.softmax(dim=-1).to(v.dtype)

        output = (attention @ v).transpose(1, 2).reshape(-1, self.window_size**2, channels)
        output = self.proj(output)
        output = _window_reverse(output, self.window_size, height, width, batch)
        if shift:
            output = torch.roll(output, shifts=(shift, shift), dims=(1, 2))
        return output[:, :original_height, :original_width, :].contiguous()


class SwinBlock(nn.Module):
    def __init__(self, channels: int, window_size: int, num_heads: int, mlp_ratio: int, shift_size: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = WindowAttention(channels, window_size, num_heads, shift_size)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * mlp_ratio),
            nn.GELU(),
            nn.Linear(channels * mlp_ratio, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class RST(nn.Module):
    """Two Swin blocks with a module level identity residual, preserving BCHW shape."""

    def __init__(self, channels: int, window_size: int = 5, num_heads: int = 2, mlp_ratio: int = 4):
        super().__init__()
        if window_size < 2:
            raise ValueError("window_size must be at least 2")
        if channels % num_heads:
            raise ValueError(f"channels={channels} must be divisible by num_heads={num_heads}")
        self.window_size = window_size
        self.block1 = SwinBlock(channels, window_size, num_heads, mlp_ratio, shift_size=0)
        self.block2 = SwinBlock(channels, window_size, num_heads, mlp_ratio, shift_size=window_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x.permute(0, 2, 3, 1).contiguous()
        output = self.block2(self.block1(shortcut)) + shortcut
        return output.permute(0, 3, 1, 2).contiguous()
