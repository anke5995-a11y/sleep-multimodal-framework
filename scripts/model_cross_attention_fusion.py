"""Coupling-Aware Fusion (CAF) module for respiration-EEG feature modulation.

Explicitly extracts differentiable respiration-EEG coupling features (band-envelope
correlations and phase-amplitude coupling) over multi-epoch windows and applies
FiLM gating to modality encoder representations.

Windowing:
Coupling features are computed over multi-epoch blocks (default 10 epochs = 5 min
in `CAF`, or full sequence windows in `CouplingExtractor`) and broadcast to each
epoch within the block to reduce estimation variance across respiratory cycles.

Standalone module decoupled from `scripts/train_sleep_staging.py`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 128.0
EPOCH_N = 3840

EEG_BANDS = (
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("sigma", 12.0, 16.0),
    ("beta", 13.0, 30.0),
)
RESP_BAND = (0.10, 0.50)


def _band_mask(n: int, fs: float, lo: float, hi: float, device, dtype) -> torch.Tensor:
    f = torch.fft.rfftfreq(n, d=1.0 / fs, device=device, dtype=dtype)
    return ((f >= lo) & (f <= hi)).to(dtype)


def _analytic(x: torch.Tensor) -> torch.Tensor:
    """Compute the Hilbert analytic signal for `x: [B, N]` -> complex `[B, N]`.

    Uses full complex FFT/IFFT so the imaginary quadrature component is preserved
    (real part equals `x`; magnitude equals the instantaneous amplitude envelope).
    """
    n = x.shape[-1]
    X = torch.fft.fft(x, dim=-1)
    h = torch.zeros(n, device=x.device, dtype=x.dtype)
    h[0] = 1.0
    if n % 2 == 0:
        h[1:n // 2] = 2.0
        h[n // 2] = 1.0
    else:
        h[1:(n + 1) // 2] = 2.0
    return torch.fft.ifft(X * h, dim=-1)


def _smooth(x: torch.Tensor, win: int) -> torch.Tensor:
    """Same-length moving average along the time axis (`x: [B, N]`).

    Implemented with prefix sums in O(N) time rather than 1D convolution to avoid
    high overhead on long multi-epoch sequences.
    """
    if win <= 1:
        return x
    pad = win // 2
    xp = F.pad(x.unsqueeze(1), (pad, win - 1 - pad), mode="replicate").squeeze(1)
    cs = torch.cumsum(xp, dim=-1)
    cs = F.pad(cs, (1, 0))
    return (cs[..., win:] - cs[..., :-win]) / win


def _zscore(x: torch.Tensor) -> torch.Tensor:
    mu = x.mean(-1, keepdim=True)
    sd = x.std(-1, keepdim=True).clamp_min(1e-6)
    return (x - mu) / sd


class CouplingExtractor(nn.Module):
    """Parameter-free, differentiable sequence-level respiration-EEG coupling extractor.

    Produces 15 features per window: `[env_corr0(5), env_corr_best(5), pac(5)]`
    across the 5 EEG frequency bands:
      - `env_corr0`: zero-lag Pearson correlation between respiration and EEG band envelopes.
      - `env_corr_best`: maximum correlation over +/-`lag_s` shifts to allow conduction lag.
      - `pac`: phase-amplitude coupling magnitude `|E[z(env) * exp(i * phi_resp)]|`.
    """

    def __init__(self, fs: float = FS, bands=EEG_BANDS, resp_band=RESP_BAND,
                 smooth_s: float = 1.0, lag_s: float = 1.5):
        super().__init__()
        self.fs = float(fs)
        self.bands = tuple(bands)
        self.resp_band = tuple(resp_band)
        self.smooth_win = max(1, int(round(smooth_s * self.fs)))
        step = max(1, int(round(0.75 * self.fs)))
        n_lag = int(round(lag_s * self.fs))
        self.lags = list(range(-n_lag, n_lag + 1, step))
        self.band_names = [b[0] for b in self.bands]
        self.out_dim = 3 * len(self.band_names)
        self._mask_cache: dict = {}

    def _mask(self, n: int, lo: float, hi: float, ref: torch.Tensor) -> torch.Tensor:
        key = (n, lo, hi, ref.device.type, ref.device.index, str(ref.dtype))
        if key not in self._mask_cache:
            if len(self._mask_cache) >= 64:
                self._mask_cache.clear()
            self._mask_cache[key] = _band_mask(n, self.fs, lo, hi, ref.device, ref.dtype)
        return self._mask_cache[key]

    def _bandpass(self, x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        m = self._mask(x.shape[-1], lo, hi, x)
        return torch.fft.irfft(torch.fft.rfft(x, dim=-1) * m, n=x.shape[-1], dim=-1)

    def forward(self, eeg: torch.Tensor, resp: torch.Tensor) -> torch.Tensor:
        """Extract coupling features from aligned `eeg` and `resp` tensors `[B, N]` -> `[B, 15]`.

        Runs outside autocast in float32 to preserve FFT and complex-phase precision.
        """
        with torch.autocast(device_type=eeg.device.type, enabled=False):
            return self._forward(eeg, resp)

    def _forward(self, eeg: torch.Tensor, resp: torch.Tensor) -> torch.Tensor:
        assert eeg.shape == resp.shape and eeg.dim() == 2, \
            f"Expected matching [B, N] tensors, got {tuple(eeg.shape)} / {tuple(resp.shape)}"
        # Run FFT and Hilbert operations in float32 for numerical stability
        eeg, resp = eeg.float(), resp.float()
        r = self._bandpass(resp, *self.resp_band)
        r_ana = _analytic(r)
        r_env = _smooth(r_ana.abs(), self.smooth_win)
        r_phase = torch.angle(r_ana)

        zr = _zscore(r_env)
        feats = []
        for name, lo, hi in self.bands:
            e = self._bandpass(eeg, lo, hi)
            e_env = _smooth(_analytic(e).abs(), self.smooth_win)
            ze = _zscore(e_env)
            corr0 = (zr * ze).mean(-1)
            best = torch.full_like(corr0, -2.0)
            for k in self.lags:
                best = torch.maximum(best, (zr * torch.roll(ze, shifts=k, dims=-1)).mean(-1))
            pac = torch.polar(ze, r_phase).mean(-1).abs()
            feats += [corr0, best, pac]
        return torch.stack(feats, dim=-1)


class FiLMGate(nn.Module):
    """Modulate encoder features with coupling vector via FiLM: h' = h * (1 + gamma(c)) + beta(c)."""

    def __init__(self, c_dim: int, feat_dim: int, hidden: int = 64, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c_dim, hidden), nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(hidden, 2 * feat_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)     # Initialize as identity so training starts from baseline

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        g, b = self.net(c).chunk(2, dim=-1)
        return h * (1.0 + g) + b


class CAF(nn.Module):
    """Coupling-Aware Fusion: apply block-level coupling FiLM gates to target modalities.

    `gate_mods` selects which modality representations are modulated (default `("eeg",)`).
    """

    def __init__(self, feat_dim: int = 128, gate_mods=("eeg",), bands=EEG_BANDS,
                 fs: float = FS, block_epochs: int = 10):
        super().__init__()
        self.extractor = CouplingExtractor(fs=fs, bands=bands)
        self.gate_mods = tuple(gate_mods)
        # Compute coupling per `block_epochs` block (default 10 = 5 min) and broadcast
        # within each block to keep full-night evaluation FFT cost bounded.
        self.block_epochs = max(1, int(block_epochs))
        self.gates = nn.ModuleDict({m: FiLMGate(self.extractor.out_dim, feat_dim)
                                    for m in self.gate_mods})

    def forward(self, hs: dict, eeg: torch.Tensor, resp: torch.Tensor):
        """Apply coupling-gated FiLM to `hs: {mod: [B, L, D]}` using `eeg` (`[B, L, T]` or `[B, L, C, T]`) and `resp` (`[B, L, T]`)."""
        if eeg.dim() == 4:
            eeg = eeg[:, :, 0, :]
        B, L, T = eeg.shape
        k = self.block_epochs
        nb = (L + k - 1) // k
        pad = nb * k - L
        e = eeg.reshape(B, L * T)
        r = resp.reshape(B, L * T)
        if pad:
            pad_n = pad * T
            # Use reflect padding (iteratively if shorter than pad_n) to avoid constant-tail artifacts
            while pad_n > 0:
                step = min(pad_n, max(1, e.shape[-1] - 1))
                mode = "reflect" if e.shape[-1] > 1 else "replicate"
                e = F.pad(e, (0, step), mode=mode)
                r = F.pad(r, (0, step), mode=mode)
                pad_n -= step
        e = e.reshape(B * nb, k * T)
        r = r.reshape(B * nb, k * T)
        cb = self.extractor(e, r).reshape(B, nb, -1)                         # [B,nb,15]
        cb = cb[:, :, None, :].expand(B, nb, k, -1).reshape(B, nb * k, -1)
        c = cb[:, :L, :]
        ref = next(iter(hs.values()))
        c = c.to(ref.dtype)                                                  # [B,L,15]
        out = dict(hs)
        for m in self.gate_mods:
            if m in out:
                out[m] = self.gates[m](out[m], c)
        return out, c
