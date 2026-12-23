"""Dual-encoder architecture for EEG-respiration shared representation learning.

Design choices:
- Native respiration is sampled at 1 Hz (30 samples per 30 s epoch), so the
  respiratory branch operates directly on the 30-point sequence with a compact
  temporal convolutional network to avoid overfitting interpolation artifacts.
- Both modality branches are randomly initialized and mapped via MLP projection
  heads into a shared embedding space trained with symmetric InfoNCE loss.
- `DualEncoder.forward` returns a tuple `(z_eeg, z_resp)` of unnormalized
  embeddings for use with standalone contrastive training loops.
"""

import torch
import torch.nn as nn

from .layers import ConvBlock


class EEGEncoder(nn.Module):
    """EEG encoder: 1D convolutional stack followed by a BiLSTM and temporal mean pooling.

    The convolutional stack captures local waveform features (~1 s receptive field),
    while the BiLSTM integrates slower dynamics spanning multiple respiratory cycles (~4 s).
    """

    def __init__(self, in_channels: int = 3, conv_filters=(64, 128, 256),
                 conv_kernels=(50, 8, 8), conv_strides=(6, 1, 1),
                 lstm_hidden: int = 128, lstm_layers: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        blocks = []
        ch_in = in_channels
        for ch_out, k, s in zip(conv_filters, conv_kernels, conv_strides):
            blocks.append(ConvBlock(ch_in, ch_out, k, stride=s, pool_size=2, dropout=dropout))
            ch_in = ch_out
        self.conv_blocks = nn.ModuleList(blocks)
        self.lstm = nn.LSTM(
            input_size=conv_filters[-1], hidden_size=lstm_hidden,
            num_layers=lstm_layers, batch_first=True, bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.out_dim = lstm_hidden * 2

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        """eeg: [B, C, T] -> [B, out_dim]"""
        x = eeg
        for block in self.conv_blocks:
            x = block(x)                       # [B, 256, T']
        x = x.transpose(1, 2)                  # [B, T', 256]
        x, _ = self.lstm(x)                    # [B, T', 256]
        return x.mean(dim=1)


class RespEncoder(nn.Module):
    """Compact 1D convolutional encoder for 30-sample (1 Hz) respiration epochs.

    Three convolutional layers with one 2x pooling stage span ~2-3 respiratory cycles
    while keeping parameter count small to prevent overfitting.
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(1, 16, 5, stride=1, dropout=dropout),
            ConvBlock(16, 32, 5, stride=1, dropout=dropout),
            ConvBlock(32, 32, 3, stride=1, pool_size=2, dropout=dropout),
        )
        self.out_dim = 32

    def forward(self, resp: torch.Tensor) -> torch.Tensor:
        """resp: [B, T] (T=30 at 1 Hz) -> [B, out_dim]"""
        x = resp.unsqueeze(1)          # [B, 1, T]
        x = self.net(x)                # [B, 32, T']
        return x.mean(dim=-1)


class DualEncoder(nn.Module):
    """Dual-modality encoder with modality-specific MLP projection heads."""

    def __init__(self, in_channels: int = 3, embed_dim: int = 64,
                 hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.eeg_encoder = EEGEncoder(in_channels=in_channels, dropout=dropout)
        self.resp_encoder = RespEncoder(dropout=dropout)
        self.eeg_proj = nn.Sequential(
            nn.Linear(self.eeg_encoder.out_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.resp_proj = nn.Sequential(
            nn.Linear(self.resp_encoder.out_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.embed_dim = embed_dim
        # Marker flag indicating this model consumes respiratory inputs
        self.use_respiration = True

    def forward(self, eeg: torch.Tensor, resp: torch.Tensor):
        """Return unnormalized embeddings `(z_eeg, z_resp)`, each of shape [B, embed_dim]."""
        h_eeg = self.eeg_encoder(eeg)
        h_resp = self.resp_encoder(resp)
        return self.eeg_proj(h_eeg), self.resp_proj(h_resp)


class InfoNCELoss(nn.Module):
    """Cross-modal InfoNCE loss with optional learnable temperature and negative masking.

    Supports masking temporally adjacent same-subject negatives whose high respiratory
    autocorrelation would otherwise dominate contrastive gradients.
    """

    def __init__(self, init_temperature: float = 0.1, learn_temperature: bool = True):
        super().__init__()
        # Logits are scaled as `a @ b.T / tau`, so store log(tau) directly.
        log_t = torch.tensor(float(torch.log(torch.tensor(init_temperature))))
        if learn_temperature:
            self.log_temperature = nn.Parameter(log_t)
        else:
            self.register_buffer("log_temperature", log_t)

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor,
                valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Compute InfoNCE loss for aligned embedding pairs `z_a`, `z_b` of shape [B, d].

        Args:
            valid_mask: Optional [B, B] boolean mask where True allows `(i, j)` as a
                negative pair; diagonal positives `(i, i)` are always retained.
        """
        a = nn.functional.normalize(z_a, dim=1)
        b = nn.functional.normalize(z_b, dim=1)
        tau = torch.exp(self.log_temperature).clamp(min=1e-3)
        logits = a @ b.t() / tau                       # [B, B]

        n = logits.shape[0]
        idx = torch.arange(n, device=logits.device)
        if valid_mask is not None:
            neg_ok = valid_mask.clone()
            neg_ok[idx, idx] = True                    # Always retain diagonal positive pairs
            logits = logits.masked_fill(~neg_ok, float("-inf"))

        return nn.functional.cross_entropy(logits, idx)
