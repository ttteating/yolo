"""PyTorch HFP and SDP modules adapted from the official HS-FPN code."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _dct_matrix(size: int, device: torch.device) -> torch.Tensor:
    positions = torch.arange(size, device=device, dtype=torch.float32)
    matrix = torch.cos(math.pi * (2 * positions[None, :] + 1) * positions[:, None] / (2 * size))
    matrix *= math.sqrt(2 / size)
    matrix[0] /= math.sqrt(2)
    return matrix


class DCTHighPass(nn.Module):
    """Apply the orthonormal DCT high-pass mask used by HS-FPN."""

    def __init__(self, ratio: float = 0.25):
        super().__init__()
        if not 0 <= ratio <= 1:
            raise ValueError(f"ratio must be between 0 and 1, got {ratio}")
        self.ratio = float(ratio)
        self._cache: dict[tuple[int, int, str], tuple[torch.Tensor, ...]] = {}

    def _get_basis(self, height: int, width: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        key = (height, width, str(device))
        if key not in self._cache:
            row = _dct_matrix(height, device)
            column = _dct_matrix(width, device)
            mask = torch.ones((height, width), device=device, dtype=torch.float32)
            mask[: int(height * self.ratio), : int(width * self.ratio)] = 0
            self._cache[key] = (row, column, mask)
        return self._cache[key]

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        _, _, height, width = feature.shape
        with torch.autocast(device_type=feature.device.type, enabled=False):
            row, column, mask = self._get_basis(height, width, feature.device)
            spectrum = row @ feature.float() @ column.t()
            high_frequency = row.t() @ (spectrum * mask) @ column
        return high_frequency.to(feature.dtype)


class HFP(nn.Module):
    """High-frequency perception block for a stride-8 feature map."""

    def __init__(self, channels: int, ratio: float = 0.25, pool_size: int = 8, groups: int = 32):
        super().__init__()
        if channels % groups:
            raise ValueError(f"channels={channels} must be divisible by groups={groups}")
        self.pool_size = pool_size
        self.high_pass = DCTHighPass(ratio)
        self.channel_conv1 = nn.Conv2d(channels, channels, 1, groups=groups, bias=True)
        self.channel_conv2 = nn.Conv2d(channels, channels, 1, groups=groups, bias=True)
        self.out_conv = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        self.out_norm = nn.GroupNorm(groups, channels)
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        high = self.high_pass(feature)
        maximum = F.adaptive_max_pool2d(high, self.pool_size)
        average = F.adaptive_avg_pool2d(high, self.pool_size)
        maximum = F.relu(maximum).flatten(2).sum(-1).unsqueeze(-1).unsqueeze(-1)
        average = F.relu(average).flatten(2).sum(-1).unsqueeze(-1).unsqueeze(-1)
        channel_score = F.relu(self.channel_conv1(maximum)) + F.relu(self.channel_conv1(average))
        channel_mask = torch.sigmoid(F.relu(self.channel_conv2(channel_score)))
        spatial = feature * high
        channel = feature * channel_mask
        enhanced = self.out_norm(F.relu(self.out_conv(spatial + channel)))
        return feature + self.gain * (enhanced - feature)


class SDP(nn.Module):
    """Block-wise cross-attention from upsampled P4 into P3."""

    def __init__(self, channels: int, high_channels: int, block_size: int = 10, groups: int = 32):
        super().__init__()
        if channels % groups:
            raise ValueError(f"channels={channels} must be divisible by groups={groups}")
        self.block_size = block_size
        self.query = nn.Conv2d(channels, channels, 1, bias=True)
        self.key = nn.Conv2d(high_channels, channels, 1, bias=True)
        self.query_norm = nn.GroupNorm(groups, channels)
        self.key_norm = nn.GroupNorm(groups, channels)
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        if len(features) != 2:
            raise ValueError(f"SDP expects [p3, p4_up], got {len(features)} tensors")
        low, high = features
        if high.shape[-2:] != low.shape[-2:]:
            raise ValueError(f"SDP inputs must have aligned spatial shapes, got {low.shape[-2:]} and {high.shape[-2:]}")

        batch, channels, height, width = low.shape
        block = self.block_size
        padded_height = math.ceil(height / block) * block
        padded_width = math.ceil(width / block) * block
        pad = (0, padded_width - width, 0, padded_height - height)
        query = self.query_norm(F.relu(self.query(low)))
        key = self.key_norm(F.relu(self.key(high)))
        query = F.pad(query, pad)
        key = F.pad(key, pad)
        valid = torch.ones((1, 1, height, width), device=low.device, dtype=torch.bool)
        valid = F.pad(valid, pad, value=False)

        rows, columns = padded_height // block, padded_width // block
        query = query.reshape(batch, channels, rows, block, columns, block)
        query = query.permute(0, 2, 4, 3, 5, 1).reshape(-1, block * block, channels)
        key = key.reshape(batch, channels, rows, block, columns, block)
        key = key.permute(0, 2, 4, 1, 3, 5).reshape(-1, channels, block * block)
        valid = valid.reshape(1, 1, rows, block, columns, block)
        valid = valid.permute(0, 2, 4, 3, 5, 1).reshape(1, rows * columns, block * block)
        valid = valid.expand(batch, -1, -1).reshape(-1, block * block)

        with torch.autocast(device_type=low.device.type, enabled=False):
            logits = query.float() @ key.float() / math.sqrt(channels)
            logits = logits.masked_fill(~valid[:, None, :], torch.finfo(logits.dtype).min)
            attention = torch.softmax(logits, dim=-1)
            output = attention @ key.float().transpose(1, 2)

        output = output.to(low.dtype).reshape(batch, rows, columns, block, block, channels)
        output = output.permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, padded_height, padded_width)
        output = output[..., :height, :width]
        return low + self.gain * output
