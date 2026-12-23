"""Shared neural network building blocks.

Provides reusable 1D convolutional, residual, positional encoding, self-attention,
Transformer encoder, and attention-pooling layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ConvBlock(nn.Module):
    """1D convolutional block: Conv1d -> BatchNorm1d -> ReLU -> Dropout -> optional MaxPool1d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        pool_size: int | None = None,
        pool_stride: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        padding = kernel_size // 2

        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, bias=False,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if pool_size is not None:
            self.pool = nn.MaxPool1d(
                pool_size, stride=pool_stride or pool_size
            )
        else:
            self.pool = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.pool(x)
        return x


class ResidualBlock(nn.Module):
    """1D residual block with two Conv1d-BatchNorm layers and a skip connection."""

    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                                padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                                padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + residual
        x = self.relu(x)
        x = self.dropout(x)
        return x


class PositionalEncoding(nn.Module):
    """Learnable positional embeddings for sequence inputs of shape [B, T, D]."""

    def __init__(self, d_model: int, max_len: int = 2000):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        return x + self.pos_embedding[:, :x.size(1), :]


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention wrapper around `nn.MultiheadAttention` (`batch_first=True`)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        out, _ = self.attention(x, x, x, attn_mask=mask)
        return out


class TransformerEncoderLayer(nn.Module):
    """Single Transformer encoder layer with residual self-attention and feed-forward sublayers."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-Attention + Residual
        attn_out = self.self_attn(x)
        x = self.norm1(x + attn_out)

        # FFN + Residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


class AttentionPooling(nn.Module):
    """Learnable attention pooling that aggregates a sequence [B, T, D] into [B, D]."""

    def __init__(self, d_model: int):
        super().__init__()
        self.attn = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D] -> [B, D]
        weights = F.softmax(self.attn(x), dim=1)  # [B, T, 1]
        out = (x * weights).sum(dim=1)  # [B, D]
        return out
