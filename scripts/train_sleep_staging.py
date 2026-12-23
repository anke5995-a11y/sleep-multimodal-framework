#!/usr/bin/env python3
"""Multimodal supervised sequence model for 5-class sleep staging.

- Task: 5-class sleep staging (W/N1/N2/N3/R) on 30 s epochs with mask `keep & (stage >= 0)`.
- Splits: defaults to `data/processed/tri_epoch/splits.json` (subject-level 795/99/100;
  asserts `seed == 1` when present, exempting external cohorts via `--splits-file`).
- Architecture: per-modality encoders (`EEGEncoder` for EEG, `ConvStack` for ECG/resp)
  + linear-ReLU adapters + optional cross-modal attention or coupling-aware fusion (CAF)
  + BiLSTM sequence head + optional linear-chain CRF and auxiliary respiratory event head.
- Batching: chronological non-overlapping chunks (`L=32`, `chunks_per_batch=8`);
  evaluation runs over each whole-night sequence in a single pass.
- Initialization: `--init-a1` loads pretrained contrastive encoder weights (default lr `1e-4`
  vs `3e-4` from scratch).
- Outputs: `results/stage_e1/<name>/{history.json, best.pt, eval_test.json}` written
  atomically, with post-training `best.pt` reload verification on validation data.

Usage:
    python scripts/train_sleep_staging.py --smoke
    python scripts/train_sleep_staging.py --modalities eeg,ecg,resp \\
        --init-a1 results/loo_cl/a1_994_d256/best.pt --seed 0
    python scripts/train_sleep_staging.py --eval-only --ckpt results/stage_e1/<name>/best.pt \\
        --data-root data/processed/isruc_epoch --splits-file data/processed/isruc_epoch/splits.json
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src" / "analysis"), str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.shared_space import EEGEncoder          # noqa: E402
from train_contrastive_pretrain import ConvStack                  # noqa: E402
import model_cross_attention_fusion as caf_mod                                # noqa: E402

EPOCH_N = 3840                                      # 30 s @128 Hz
N_CLASSES = 5
STAGE_NAMES = ["W", "N1", "N2", "N3", "R"]
RECIPE_VERSION = "e1-stage-prereg-20261014"


# ---------------------------------------------------------------- Data

def _phase_shuffle_epochs(x: torch.Tensor, rng) -> torch.Tensor:
    """Per-epoch phase randomization: preserves magnitude spectrum while breaking cross-modal phase.

    Used as a respiration control to separate signal content from channel presence.
    DC and Nyquist phases are zeroed so irfft remains real-valued.
    """
    arr = x.float().numpy()
    S = np.fft.rfft(arr, axis=1)
    mag = np.abs(S)
    ph = rng.uniform(0.0, 2.0 * np.pi, size=S.shape)
    ph[:, 0] = 0.0
    if arr.shape[1] % 2 == 0:
        ph[:, -1] = 0.0
    out = np.fft.irfft(mag * np.exp(1j * ph), n=arr.shape[1], axis=1)
    return torch.from_numpy(out.astype(np.float16))


class SeqStore:
    """Load kept epochs chronologically per record for chunked training and full-night evaluation.

    x[m]: [n, 3840] float16; y: [n] int64 (0..4); n = count of epochs with keep & stage >= 0.
    """

    def __init__(self, data_dir: Path, records: list, mods: list, min_epochs: int = 8,
                 resp_phase_shuffle: bool = False, shuffle_seed: int = 0,
                 eeg_extra_dir: Path | None = None, eeg_extra_n: int = 0,
                 event_dir: Path | None = None):
        self.recs, self.skipped = [], []
        self.extra_n = int(eeg_extra_n)
        for ri, rec in enumerate(records):
            p = data_dir / f"{rec}.h5"
            if not p.exists():
                self.skipped.append((rec, "missing"))
                continue
            with h5py.File(p, "r") as f:
                keep = f["keep"][:]
                stage = f["stage"][:]
                mask = keep & (stage >= 0)
                idx = np.flatnonzero(mask)
                if len(idx) < min_epochs:
                    self.skipped.append((rec, "too_short"))
                    continue
                assert stage[idx].max() <= 4, f"{rec}: stage label out of range"
                x = {m: torch.from_numpy(f[m][:][idx].astype(np.float16)) for m in mods}
                # Load extra multi-channel EEG lazily via memmap to avoid excessive RAM usage.
                mm = None
                if eeg_extra_dir is not None and "eeg" in x:
                    npy = eeg_extra_dir / f"{rec}.npy"
                    if not npy.exists():
                        self.skipped.append((rec, "no_extra"))
                        continue
                    mm = np.load(npy, mmap_mode="r")
                    if self.extra_n > 0:
                        mm = mm[:, : self.extra_n, :]
                y = torch.from_numpy(stage[idx].astype(np.int64))
                ev_label = None
                if event_dir is not None:
                    # Auxiliary respiratory event labels: binary 0/1 per epoch aligned to stage epochs.
                    ep_ = event_dir / f"{rec}.npy"
                    if ep_.exists():
                        a = np.load(ep_)
                        if a.size == stage.size:
                            ev_label = torch.from_numpy(a[idx].astype(np.int8))
                if resp_phase_shuffle and "resp" in x:
                    # Phase-randomized respiration control using a deterministic per-record RNG.
                    x["resp"] = _phase_shuffle_epochs(
                        x["resp"], np.random.default_rng(shuffle_seed * 100003 + ri))
            self.recs.append({"name": rec, "x": x, "y": y, "n": int(len(idx)),
                              "idx": idx, "eeg_mm": mm, "e": ev_label})
        self.n_epochs = int(sum(r["n"] for r in self.recs))

    def sample(self, r: dict, s: int, e: int) -> dict:
        """Slice a sequence segment; concatenate extra memmap EEG channels into (C, T) if present."""
        out = {}
        mm = r.get("eeg_mm")
        for m, v in r["x"].items():
            if m == "eeg" and mm is not None:
                base = v[s:e]
                ext = torch.from_numpy(np.asarray(mm[r["idx"][s:e]], dtype=np.float16))
                out[m] = torch.cat([base.unsqueeze(1), ext], dim=1)
            else:
                out[m] = v[s:e]
        return out

    def chunks(self, L: int, min_tail: int = 8):
        """Split records into chronological non-overlapping chunks, dropping short tails (< min_tail)."""
        out = []
        for ri, r in enumerate(self.recs):
            cs = [(s, min(s + L, r["n"])) for s in range(0, r["n"], L)]
            if len(cs) > 1 and cs[-1][1] - cs[-1][0] < min_tail:
                cs = cs[:-1]
            out.extend((ri, s, e) for s, e in cs)
        return out


def augment_batch(xb: dict, mb: torch.Tensor, cfg: dict) -> dict:
    """Training-time batch augmentation applied strictly to valid (mb > 0) epochs.

    Supports amplitude scaling (per sequence and modality, 3D or 4D), additive Gaussian
    noise scaled by sequence std, and temporal cutout across modalities. Time rolling
    is avoided because padded tails would wrap into valid regions.
    """
    if not cfg:
        return xb
    B, L = mb.shape
    cut_msk = None
    if cfg.get("cutout", 0) > 0:
        width = max(1, int(round(L * cfg["cutout"])))
        starts = torch.randint(0, max(1, L - width + 1), (B,), device=mb.device)
        idx = torch.arange(L, device=mb.device)[None, :]
        cut_msk = ((idx < starts[:, None]) | (idx >= (starts[:, None] + width))).to(mb.dtype)

    for m, x in xb.items():
        extra_dims = x.dim() - 2  # 1 for [B,L,T], 2 for [B,L,C,T]
        view_b = (B,) + (1,) * (x.dim() - 1)
        view_bl = (B, L) + (1,) * extra_dims
        valid = (mb > 0).to(x.dtype).view(view_bl)
        if cfg.get("scale", 0) > 0:
            f = 1.0 + (torch.rand(view_b, device=x.device, dtype=x.dtype) * 2 - 1) * cfg["scale"]
            x = x * f
        if cfg.get("noise", 0) > 0:
            sd = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
            x = x + torch.randn_like(x) * sd * cfg["noise"] * valid
        if cut_msk is not None:
            x = x * cut_msk.to(x.dtype).view(view_bl)
        xb[m] = x * valid  # keep padded positions strictly zero
    return xb


def make_batch(store: SeqStore, items: list, device):
    """Collate [(rec_i, s, e)] into padded batch tensors (x, y, mask, event_y)."""
    mods = list(store.recs[0]["x"].keys())
    Lmax = max(e - s for _, s, e in items)
    B = len(items)
    c_extra = store.recs[0]["eeg_mm"].shape[1] if store.recs[0].get("eeg_mm") is not None else 0
    xb = {}
    for m in mods:
        shape = (B, Lmax, 1 + c_extra, EPOCH_N) if (m == "eeg" and c_extra) else (B, Lmax, EPOCH_N)
        xb[m] = torch.zeros(*shape, dtype=torch.float32)
    yb = torch.zeros(B, Lmax, dtype=torch.long)
    mb = torch.zeros(B, Lmax, dtype=torch.float32)
    has_events = any(r.get("e") is not None for r in store.recs)
    eb = torch.full((B, Lmax), -1, dtype=torch.long) if has_events else None
    for i, (ri, s, e) in enumerate(items):
        r = store.recs[ri]
        ln = e - s
        part = store.sample(r, s, e)
        for m in mods:
            xb[m][i, :ln] = part[m].float()
        yb[i, :ln] = r["y"][s:e]
        mb[i, :ln] = 1.0
        if eb is not None and r.get("e") is not None:
            eb[i, :ln] = r["e"][s:e]
    return ({m: v.to(device) for m, v in xb.items()}, yb.to(device), mb.to(device),
            (eb.to(device) if eb is not None else None))


# ---------------------------------------------------------------- Models

class CrossModalFusion(nn.Module):
    """Single-layer pre-LN Transformer block for cross-modal attention across modality tokens.

    Enables context-dependent cross-modal interaction before concatenation while preserving
    shape [B, L, M, D].
    """

    def __init__(self, n_mods: int, dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_mods = n_mods
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(2 * dim, dim))

    def forward(self, h: torch.Tensor, return_attn: bool = False):
        """h: [B, L, M, D] -> [B, L, M, D]; optionally returns [B*L, M, M] attention weights."""
        B, L, M, D = h.shape
        z = h.reshape(B * L, M, D)
        u = self.norm1(z)
        a, w = self.attn(u, u, u, need_weights=return_attn,
                         average_attn_weights=True)
        z = z + a
        z = z + self.ff(self.norm2(z))
        out = z.reshape(B, L, M, D)
        return (out, w) if return_attn else out


class LinearChainCRF(nn.Module):
    """Linear-chain CRF over sleep stages trained with NLL and decoded with Viterbi.

    Score = start[t0] + sum_t (emit_t + trans[t-1, t]) + end[t_last].
    Assumes contiguous valid positions starting at t=0 (mask=1). Runs in float32 for
    logsumexp numerical stability.
    """

    def __init__(self, n_tags: int):
        super().__init__()
        self.n_tags = n_tags
        self.trans = nn.Parameter(torch.zeros(n_tags, n_tags))
        self.start = nn.Parameter(torch.zeros(n_tags))
        self.end = nn.Parameter(torch.zeros(n_tags))

    def _gold_score(self, em: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor):
        score = self.start[tags[:, 0]] + em[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, em.shape[1]):
            emit = em[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            step = emit + self.trans[tags[:, t - 1], tags[:, t]]
            score = score + mask[:, t] * step
        last = (mask.long().sum(1) - 1).clamp(min=0)
        return score + self.end[tags.gather(1, last.unsqueeze(1)).squeeze(1)]

    def _log_z(self, em: torch.Tensor, mask: torch.Tensor):
        alpha = self.start.unsqueeze(0) + em[:, 0]
        for t in range(1, em.shape[1]):
            nxt = (torch.logsumexp(alpha.unsqueeze(2) + self.trans.unsqueeze(0), 1)
                   + em[:, t])
            alpha = torch.where(mask[:, t].unsqueeze(1) > 0, nxt, alpha)
        return torch.logsumexp(alpha + self.end.unsqueeze(0), 1)

    def neg_log_likelihood(self, em: torch.Tensor, tags: torch.Tensor,
                           mask: torch.Tensor):
        # Normalize per-sequence NLL by valid length so its scale matches per-epoch CE
        # instead of scaling linearly with sequence length L.
        nll = self._log_z(em, mask) - self._gold_score(em, tags, mask)
        n = mask.sum(1).clamp(min=1.0)
        return (nll / n).mean()

    @torch.no_grad()
    def viterbi(self, em: torch.Tensor, mask=None) -> torch.Tensor:
        """Full-sequence Viterbi decoding for unpadded evaluation batches. Returns [B, L]."""
        if mask is not None and not bool(mask.all()):
            raise ValueError("viterbi only supports unpadded full-sequence decoding")
        score = self.start.unsqueeze(0) + em[:, 0]
        backs = []
        for t in range(1, em.shape[1]):
            best, idx = (score.unsqueeze(2) + self.trans.unsqueeze(0)).max(dim=1)
            score = best + em[:, t]
            backs.append(idx)
        score = score + self.end.unsqueeze(0)
        path = score.argmax(-1)
        out = [path]
        for idx in reversed(backs):
            path = idx.gather(1, path.unsqueeze(1)).squeeze(1)
            out.append(path)
        out.reverse()
        return torch.stack(out, dim=1)


class MultiScaleEEG(nn.Module):
    """Parallel multi-scale convolutional EEG branch (fast/mid/slow receptive fields).

    Attached in parallel with EEGEncoder so pretrained eeg.* weights load unchanged,
    with multi-scale features concatenated before the adapter:
      fast  k=25  (0.2 s)  -> spindles / fast activity
      mid   k=101 (0.8 s)  -> K-complex scale
      slow  k=301 (2.4 s)  -> delta slow waves (0.5-2 Hz)
    """

    def __init__(self, in_channels: int = 1, widths=(16, 16, 16),
                 kernels=(25, 101, 301), strides=(2, 8, 16), pools: int = 4,
                 out_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, w, k, stride=s, padding=k // 2),
                nn.BatchNorm1d(w), nn.ReLU(True),
                nn.AdaptiveAvgPool1d(pools),
            ) for w, k, s in zip(widths, kernels, strides)])
        feat = sum(widths) * pools
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(feat, out_dim), nn.GELU(),
                                  nn.Dropout(dropout))
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 1, T] -> [B, out_dim]"""
        return self.proj(torch.cat([b(x) for b in self.branches], dim=1))


class StageNet(nn.Module):
    """Multimodal encoder (compatible with contrastive pretraining checkpoints) + fusion + BiLSTM head.

    Submodule names (eeg/ecg/resp) match TriEncoder for direct weight loading via --init-a1.
    fusion="concat": late concatenation (default).
    fusion="attn"  : cross-modal attention followed by concatenation.
    mods_dropout>0 : per-sample modality dropout during training.
    crf=True       : linear-chain CRF with NLL auxiliary loss and Viterbi decoding.
    """

    def __init__(self, mods, fuse_dim: int = 128, seq_hidden: int = 128,
                 dropout: float = 0.1, fusion: str = "concat",
                 mods_dropout: float = 0.0, crf: bool = False,
                 fusion_residual: bool = False, eeg_multiscale: bool = False,
                 caf: bool = False, caf_aux: bool = False, eeg_ch: int = 1,
                 event_aux: bool = False):
        super().__init__()
        self.mods = list(mods)
        self.eeg = EEGEncoder(in_channels=eeg_ch, dropout=dropout)
        self.eeg_ch = eeg_ch
        self.ecg = ConvStack(dropout=dropout)
        self.resp = ConvStack(widths=(16, 32, 64), kernels=(15, 9, 7),
                              strides=(4, 2, 2), dropout=dropout)
        # Parallel multi-scale branch attached when EEG is present (single or multi-channel).
        self.eeg_ms = (MultiScaleEEG(in_channels=eeg_ch, dropout=dropout)
                       if (eeg_multiscale and "eeg" in self.mods) else None)
        dims = {"eeg": self.eeg.out_dim + (self.eeg_ms.out_dim if self.eeg_ms else 0),
                "ecg": self.ecg.out_dim, "resp": self.resp.out_dim}
        self.adapt = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(dims[m], fuse_dim), nn.ReLU(True))
            for m in self.mods})
        self.fusion_kind = fusion
        self.fuse = (CrossModalFusion(len(self.mods), fuse_dim, dropout=dropout)
                     if fusion == "attn" and len(self.mods) > 1 else None)
        # Optional learnable bypass residual: z = fused + alpha * concat(h).
        self.fuse_residual = bool(fusion_residual) and self.fuse is not None
        self.res_scale = nn.Parameter(torch.ones(1)) if self.fuse_residual else None
        self.mods_dropout = float(mods_dropout) if len(self.mods) > 1 else 0.0
        self.seq = nn.LSTM(fuse_dim * len(self.mods), seq_hidden, num_layers=1,
                           batch_first=True, bidirectional=True)
        self.head = nn.Linear(seq_hidden * 2, N_CLASSES)
        self.crf = LinearChainCRF(N_CLASSES) if crf else None
        # Coupling-aware fusion (CAF): gates EEG features using resp-EEG coupling when both are present.
        self.caf = (caf_mod.CAF(feat_dim=fuse_dim, gate_mods=("eeg",))
                    if (caf and {"eeg", "resp"} <= set(self.mods)) else None)
        self.caf_aux = (nn.Linear(fuse_dim * len(self.mods), 15)
                        if (caf_aux and self.caf is not None) else None)
        self.aux_loss = None
        self._c = None
        # Auxiliary respiratory event head trained on sequence outputs (unused at inference).
        self.event_head = nn.Linear(seq_hidden * 2, 1) if event_aux else None
        self.event_loss = None
        self.event_pos_weight = None

    def forward(self, x: dict, event_y=None, return_event: bool = False):
        """Forward pass: x {m: [B, L, T]} -> logits [B, L, 5], with optional auxiliary event loss.

        When return_event=True, returns (logits, event_logits) for offline auxiliary evaluation.
        """
        self.event_loss = None
        hs = []
        for m in self.mods:
            if x[m].dim() == 4:
                B, L, C, T = x[m].shape
            else:
                B, L, T = x[m].shape
                C = 1
            h = getattr(self, m)(x[m].reshape(B * L, C, T))     # [B*L, d_m]
            if m == "eeg" and self.eeg_ms is not None:
                h = torch.cat([h, self.eeg_ms(x[m].reshape(B * L, C, T))], dim=-1)
            hs.append(self.adapt[m](h).reshape(B, L, -1))
        if self.training and self.mods_dropout > 0:
            # Independent Bernoulli drop per sample/modality; skip drop if any sample would lose all modalities.
            keep = (torch.rand(len(hs), B, 1, 1, device=hs[0].device)
                    > self.mods_dropout).to(hs[0].dtype)
            if bool((keep.sum(dim=0) > 0).all()):
                hs = [h * k for h, k in zip(hs, keep)]
        if self.caf is not None:
            hs_d, c = self.caf({m: h for m, h in zip(self.mods, hs)},
                               x["eeg"], x["resp"])
            hs = [hs_d[m] for m in self.mods]
            self._c = c
        if self.fuse is not None:
            fused = self.fuse(torch.stack(hs, dim=2))
            z = fused.reshape(hs[0].shape[0], hs[0].shape[1], -1)
            if self.fuse_residual:
                z = z + self.res_scale * torch.cat(hs, dim=-1)
        else:
            z = torch.cat(hs, dim=-1)
        if self.caf_aux is not None and self._c is not None:
            # Auxiliary regression predicting coupling features from fused representations (detached targets).
            self.aux_loss = F.mse_loss(self.caf_aux(z), self._c.detach())
        out, _ = self.seq(z)                                    # [B, L, 2H]
        ev = self.event_head(out).squeeze(-1) if self.event_head is not None else None
        if ev is not None and event_y is not None:
            m = event_y >= 0
            if bool(m.any()):
                self.event_loss = F.binary_cross_entropy_with_logits(
                    ev[m].float(), event_y[m].float(),
                    pos_weight=self.event_pos_weight)
        logits = self.head(out)
        return (logits, ev) if return_event else logits

    def decode(self, emissions: torch.Tensor, mask=None) -> torch.Tensor:
        """Decode stage predictions [B, L] using Viterbi if CRF is enabled, else argmax."""
        if self.crf is None:
            return emissions.argmax(-1)
        return self.crf.viterbi(emissions.float(), mask)


class EMA:
    """Exponential moving average (EMA) of floating-point weights for evaluation and saving."""

    def __init__(self, model, decay: float):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}
        self.backup = {}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def apply(self, model):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if k in self.shadow}
        model.load_state_dict({**model.state_dict(), **self.shadow})

    def restore(self, model):
        if self.backup:
            model.load_state_dict({**model.state_dict(), **self.backup})
            self.backup = {}


def load_a1_encoder(model: StageNet, path: str):
    """Load matching encoder weights from a contrastive checkpoint (leaving adapters/heads random)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    own = model.state_dict()
    hit = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    own.update(hit)
    model.load_state_dict(own)
    miss = [k for k in sd if k not in hit]
    return len(hit), miss


def widen_eeg_first_conv(model: StageNet, path: str, n_ch: int) -> bool:
    """Replicate single-channel pretrained conv1 weights across n_ch EEG channels (scaled by 1/n_ch).

    Preserves initial activation scale when fine-tuning multi-channel EEG from single-channel weights.
    """
    if n_ch <= 1:
        return False
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    key = "eeg.conv_blocks.0.conv.weight"
    if key not in sd:
        return False
    w = sd[key]
    if w.shape[1] != 1:
        return False
    with torch.no_grad():
        model.eeg.conv_blocks[0].conv.weight.copy_(
            w.repeat(1, n_ch, 1) / n_ch)
    return True


# ---------------------------------------------------------------- Metrics & Evaluation

def compute_metrics(preds: np.ndarray, labels: np.ndarray) -> dict:
    from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
    cm = confusion_matrix(labels, preds, labels=list(range(N_CLASSES)))
    return {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(labels, preds)),
        "per_stage_recall": {
            STAGE_NAMES[i]: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None)
            for i in range(N_CLASSES)},
        "confusion": cm.tolist(),
        "n_epochs": int(len(labels)),
    }


def five_min_agg(P_list: list, Y_list: list, w: int = 10) -> dict:
    """Non-overlapping 5-min majority-vote stage aggregation (secondary summary metric)."""
    ok, tot = 0, 0
    for p, y in zip(P_list, Y_list):
        n = (len(p) // w) * w
        if n == 0:
            continue
        pb = p[:n].reshape(-1, w)
        yb = y[:n].reshape(-1, w)
        py = np.array([np.bincount(r, minlength=N_CLASSES).argmax() for r in pb])
        yy = np.array([np.bincount(r, minlength=N_CLASSES).argmax() for r in yb])
        ok += int((py == yy).sum())
        tot += len(py)
    return {"accuracy": (float(ok / tot) if tot else None), "n_windows": tot,
            "window_epochs": w}


def focal_cross_entropy(logits: torch.Tensor, target: torch.Tensor, gamma: float,
                        weight=None) -> torch.Tensor:
    """Per-sample multi-class Focal Loss (unreduced). Reduces to weighted CE when gamma=0.

    Upcasts fp16/bf16 logits to float32 for numerical stability in (1 - p)^gamma * log(p).
    """
    if logits.dtype in (torch.bfloat16, torch.float16):
        logits = logits.float()
    logp = F.log_softmax(logits, dim=-1)
    logpt = logp.gather(1, target.unsqueeze(1)).squeeze(1)
    pt = logpt.exp()
    loss = -((1.0 - pt) ** gamma) * logpt
    if weight is not None:
        loss = loss * weight[target]
    return loss


@torch.no_grad()
def eval_store(model: StageNet, store: SeqStore, device, use_amp: bool,
               want_agg5: bool = True) -> dict:
    """Evaluate whole-night sequences in one pass per record and return aggregate + per-record metrics."""
    model.eval()
    P, Y, per_rec = [], [], {}
    for r in store.recs:
        x = {m: v.unsqueeze(0).float().to(device)
             for m, v in store.sample(r, 0, r["n"]).items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x)
        # Decode with Viterbi if CRF is enabled, otherwise per-epoch argmax.
        p = model.decode(logits.float())[0].cpu().numpy()
        y = r["y"].numpy()
        P.append(p)
        Y.append(y)
        per_rec[r["name"]] = float((p == y).mean())
    preds, labels = np.concatenate(P), np.concatenate(Y)
    out = compute_metrics(preds, labels)
    out["per_record_accuracy_mean"] = float(np.mean(list(per_rec.values())))
    out["per_record_accuracy_std"] = float(np.std(list(per_rec.values())))
    out["per_record_accuracy"] = per_rec
    out["n_records"] = len(store.recs)
    if want_agg5:
        out["acc_5min_agg"] = five_min_agg(P, Y)
    return out


# ---------------------------------------------------------------- Main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["train", "official"], default="train")
    ap.add_argument("--data-root", default=None, help="Override data directory (default: tri_epoch/<pipeline>)")
    ap.add_argument("--splits-file", default=None, help="Override splits JSON path (default: tri_epoch/splits.json)")
    ap.add_argument("--modalities", default="eeg,ecg,resp")
    ap.add_argument("--init-a1", default="", help="Path to pretrained contrastive checkpoint best.pt (empty = train from scratch)")
    ap.add_argument("--init-stage", default="",
                    help="Initialize full staging model from an existing checkpoint (architecture must match)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--chunks-per-batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8, help="Early stopping patience in epochs without val accuracy improvement")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None,
                    help="Learning rate (default: 1e-4 with --init-a1, 3e-4 from scratch)")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--fuse-dim", type=int, default=128)
    ap.add_argument("--seq-hidden", type=int, default=128)
    ap.add_argument("--class-weight", action="store_true",
                    help="Enable class-weighted cross-entropy loss")
    ap.add_argument("--class-weight-beta", type=float, default=1.0,
                    help="Class weight exponent: w proportional to p^-beta, normalized to E_p[w]=1 (default: 1.0)")
    ap.add_argument("--class-weight-cap", type=float, default=0.0,
                    help="Upper cap on per-class weight (<=0 disables capping); renormalized after capping")
    ap.add_argument("--fusion", choices=["concat", "attn"], default="concat",
                    help="Fusion mode: concat (late concatenation) or attn (cross-modal attention + concat)")
    ap.add_argument("--fusion-residual", action="store_true",
                    help="Add learnable bypass residual z = fused + alpha * concat(h) for --fusion attn")
    ap.add_argument("--modality-dropout", type=float, default=0.0,
                    help="Per-sample modality dropout probability during training (0 = disabled)")
    ap.add_argument("--focal-loss", type=float, default=0.0,
                    help="Focal Loss gamma (>0 enables Focal Loss, 0 = standard CE)")
    ap.add_argument("--eeg-multiscale", action="store_true",
                    help="Add parallel multi-scale EEG branch (k=25/101/301) without altering base eeg.* weights")
    ap.add_argument("--resp-phase-shuffle", action="store_true",
                    help="Apply per-epoch phase randomization to respiration signal (preserves power spectrum)")
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="Cross-entropy label smoothing factor (0 = disabled)")
    ap.add_argument("--eeg-extra-dir", type=str, default="",
                    help="Directory containing extra multi-channel EEG .npy files (empty = single-channel C4)")
    ap.add_argument("--eeg-extra-n", type=int, default=0,
                    help="Use only the first N extra channels (0 = all available; 5 = 6-channel EEG total)")
    ap.add_argument("--event-aux", type=float, default=0.0,
                    help="Auxiliary respiratory event BCE loss weight lambda (0 = disabled)")
    ap.add_argument("--event-dir", type=str, default="",
                    help="Directory containing per-epoch binary respiratory event labels (.npy)")
    ap.add_argument("--event-pos-weight", type=float, default=1.0,
                    help="Positive class weight for auxiliary event BCE loss")
    ap.add_argument("--eeg-ch", type=int, default=1,
                    help="Number of EEG input channels (1 = C4; 6 or 8 with extra channels)")
    ap.add_argument("--balanced-softmax", type=float, default=0.0,
                    help="Balanced Softmax strength tau: logits += tau * log(class_prior) during training only")
    ap.add_argument("--ema-decay", type=float, default=0.0,
                    help="Weight EMA decay rate (0 = disabled, e.g. 0.999)")
    ap.add_argument("--aug", action="store_true",
                    help="Enable training-time signal augmentation (scale + Gaussian noise + temporal cutout)")
    ap.add_argument("--aug-scale", type=float, default=0.1, help="Amplitude scaling range (default: 0.1)")
    ap.add_argument("--aug-noise", type=float, default=0.02, help="Gaussian noise std relative to signal std (default: 0.02)")
    ap.add_argument("--aug-cutout", type=float, default=0.1, help="Temporal cutout fraction (default: 0.1)")
    ap.add_argument("--caf", action="store_true",
                    help="Enable coupling-aware fusion (FiLM gating on EEG from resp-EEG coupling; requires eeg+resp)")
    ap.add_argument("--caf-aux", action="store_true",
                    help="Enable auxiliary coupling regression head (requires --caf)")
    ap.add_argument("--caf-aux-weight", type=float, default=0.1,
                    help="Auxiliary coupling loss weight lambda (default: 0.1)")
    ap.add_argument("--crf", action="store_true",
                    help="Enable linear-chain CRF (NLL auxiliary loss + Viterbi decoding)")
    ap.add_argument("--crf-weight", type=float, default=1.0,
                    help="Weight for CRF NLL loss (active when --crf is set)")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-only", action="store_true", help="Evaluate an existing checkpoint only (requires --ckpt)")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--split", default="test", help="Split key to evaluate when --eval-only is set")
    ap.add_argument("--out", default=None, help="Output JSON path when --eval-only is set")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    mods = [m.strip() for m in args.modalities.split(",") if m.strip()]
    assert mods and all(m in ("eeg", "ecg", "resp") for m in mods), mods

    import random
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = args.amp and device == "cuda"

    data_dir = (Path(args.data_root) if args.data_root
                else ROOT / "data" / "processed" / "tri_epoch" / args.pipeline)
    splits_file = (Path(args.splits_file) if args.splits_file
                   else ROOT / "data" / "processed" / "tri_epoch" / "splits.json")
    splits = json.loads(splits_file.read_text(encoding="utf-8"))
    if "seed" in splits:
        assert int(splits["seed"]) == 1, \
            f"splits seed={splits['seed']}, expected seed=1 (override with --splits-file if needed)"

    lr = args.lr if args.lr is not None else (1e-4 if args.init_a1 else 3e-4)
    name = args.name or (f"e1_{'-'.join(mods)}_"
                         f"{'a1init' if args.init_a1 else 'scratch'}_seed{args.seed}")
    if args.smoke and args.name is None:
        name = "smoke_" + name
    out_dir = ROOT / "results" / "stage_e1" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = {**vars(args), "modalities_list": mods, "lr_resolved": lr,
                "recipe": RECIPE_VERSION, "data_dir": str(data_dir),
                "splits_file": str(splits_file),
                "splits_seed": int(splits["seed"]) if "seed" in splits else None,
                "device": device, "use_amp": use_amp}

    # ---------------- Eval-only path (external cohorts / re-evaluation)
    if args.eval_only:
        assert args.ckpt, "--eval-only requires --ckpt"
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        # Rebuild model architecture from checkpoint args so state_dict keys match.
        ck_args = ck.get("args", {}) if isinstance(ck, dict) else {}
        ck_mods = ck_args.get("modalities_list", mods)
        if isinstance(ck_mods, str):
            ck_mods = [m.strip() for m in ck_mods.split(",") if m.strip()]
        mods = list(ck_mods)
        model = StageNet(mods,
                         int(ck_args.get("fuse_dim", args.fuse_dim)),
                         int(ck_args.get("seq_hidden", args.seq_hidden)),
                         float(ck_args.get("dropout", args.dropout)),
                         fusion=ck_args.get("fusion", "concat"),
                         mods_dropout=0.0,
                         crf=bool(ck_args.get("crf", False)),
                         fusion_residual=bool(ck_args.get("fusion_residual", False)),
                         eeg_multiscale=bool(ck_args.get("eeg_multiscale", False)),
                         caf=bool(ck_args.get("caf", False)),
                         caf_aux=bool(ck_args.get("caf_aux", False)),
                         eeg_ch=int(ck_args.get("eeg_ch", 1)),
                         event_aux=bool(ck_args.get("event_aux", 0) or 0),
                         ).to(device)
        model.load_state_dict(ck["model"])
        store = SeqStore(data_dir, splits[args.split], mods,
                         resp_phase_shuffle=args.resp_phase_shuffle,
                         shuffle_seed=args.seed,
                         eeg_extra_dir=(Path(args.eeg_extra_dir) if args.eeg_extra_dir else None),
                         eeg_extra_n=args.eeg_extra_n,
                         event_dir=None)
        m = eval_store(model, store, device, use_amp)
        out_path = Path(args.out) if args.out else out_dir / f"eval_{args.split}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Match training output schema (test_metrics / splits) for downstream scripts.
        out = {"recipe": RECIPE_VERSION, "name": name, "modalities": mods,
               "eval_only": True, "ckpt": str(args.ckpt),
               "splits": {"file": str(splits_file),
                          "seed": resolved["splits_seed"],
                          "n_test_records": len(store.recs)},
               "test_metrics": m, "args": resolved}
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, out_path)
        print(json.dumps({k: v for k, v in m.items()
                          if k != "per_record_accuracy"}, indent=1,
                         ensure_ascii=False), flush=True)
        return

    # ---------------- Training path
    train_recs, val_recs = splits["train"], splits["val"]
    if args.smoke:
        train_recs, val_recs = train_recs[:4], val_recs[:2]
        args.epochs, args.eval_every, args.chunks_per_batch = 2, 1, 4
        resolved.update({"epochs": 2, "eval_every": 1, "chunks_per_batch": 4,
                         "smoke": True})

    print(f"== Loading data (train {len(train_recs)} / val {len(val_recs)} records)...", flush=True)
    t0 = time.time()
    shuf = dict(resp_phase_shuffle=args.resp_phase_shuffle, shuffle_seed=args.seed)
    extra = Path(args.eeg_extra_dir) if args.eeg_extra_dir else None
    ev_dir = (Path(args.event_dir) if (args.event_dir and args.event_aux > 0) else None)
    tr = SeqStore(data_dir, train_recs, mods, eeg_extra_dir=extra,
                  eeg_extra_n=args.eeg_extra_n,
                  event_dir=ev_dir, **shuf)
    va = SeqStore(data_dir, val_recs, mods, eeg_extra_dir=extra,
                  eeg_extra_n=args.eeg_extra_n,
                  event_dir=ev_dir, **shuf)
    print(f"   train epochs {tr.n_epochs} / val epochs {va.n_epochs} "
          f"({time.time()-t0:.0f}s; skipped {len(tr.skipped)+len(va.skipped)})", flush=True)
    assert tr.n_epochs > 0 and va.n_epochs > 0, "Empty train/val dataset"

    model = StageNet(mods, args.fuse_dim, args.seq_hidden, args.dropout,
                     eeg_ch=args.eeg_ch,
                     event_aux=bool(args.event_aux > 0),
                     fusion=args.fusion, mods_dropout=args.modality_dropout,
                     crf=args.crf, fusion_residual=args.fusion_residual,
                     eeg_multiscale=args.eeg_multiscale,
                     caf=args.caf, caf_aux=args.caf_aux).to(device)
    if model.event_head is not None:
        model.event_pos_weight = torch.tensor(float(args.event_pos_weight), device=device)
    crf_tag = f"on(weight={args.crf_weight:g})" if model.crf is not None else "off"
    ms_tag = "on(k=25/101/301)" if model.eeg_ms is not None else "off"
    print(f"   Architecture: fusion={args.fusion}"
          f" (active={('attn' if model.fuse is not None else 'concat')}"
          f"{'+residual' if model.fuse_residual else ''})"
          f" / eeg_multiscale={ms_tag}"
          f" / modality_dropout={model.mods_dropout:g} / crf={crf_tag}"
          f" / aug={('on' if args.aug else 'off')}"
          f" / caf={'on' if model.caf is not None else 'off'}"
          f"{'+aux' if model.caf_aux is not None else ''}"
          f" / resp_phase_shuffle={args.resp_phase_shuffle}"
          f" / focal_gamma={args.focal_loss:g}"
          + (f" / event_aux=w{args.event_aux:g}(pos_w={args.event_pos_weight:g})"
             if model.event_head is not None else ""), flush=True)
    init_info = None
    if args.init_a1:
        n_hit, miss = load_a1_encoder(model, args.init_a1)
        if args.eeg_ch > 1 and widen_eeg_first_conv(model, args.init_a1, args.eeg_ch):
            print(f"   Multi-channel conv1: replicated pretrained weights across {args.eeg_ch} channels (scaled by 1/{args.eeg_ch})", flush=True)
        init_info = {"ckpt": args.init_a1, "loaded_keys": n_hit,
                     "n_not_loaded": len(miss), "not_loaded_head": miss[:20]}
        print(f"   Pretrained init: loaded {n_hit} keys ({len(miss)} skipped: adapters/heads)", flush=True)

    if args.init_stage:
        ck2 = torch.load(args.init_stage, map_location="cpu", weights_only=False)
        sd2 = ck2.get("model", ck2) if isinstance(ck2, dict) else ck2
        own2 = model.state_dict()
        hit2 = {k: v for k, v in sd2.items()
                if k in own2 and own2[k].shape == v.shape}
        own2.update(hit2)
        model.load_state_dict(own2)
        init_info = {"stage_ckpt": args.init_stage, "loaded_keys": len(hit2),
                     "total_keys": len(sd2)}
        print(f"   Full-model init: loaded {len(hit2)}/{len(sd2)} keys from stage checkpoint", flush=True)

    log_prior = None
    if args.balanced_softmax > 0:
        cnt = np.bincount(np.concatenate([r["y"].numpy() for r in tr.recs]),
                          minlength=N_CLASSES).astype(np.float64)
        pr = cnt / cnt.sum()
        log_prior = torch.tensor(np.log(np.maximum(pr, 1e-8)), dtype=torch.float32,
                                 device=device)
        print("   Balanced Softmax: class priors " + " ".join(f"{v:.3f}" for v in pr)
              + f", tau={args.balanced_softmax}", flush=True)

    weight = None
    if args.class_weight:
        cnt = np.bincount(np.concatenate([r["y"].numpy() for r in tr.recs]),
                          minlength=N_CLASSES).astype(np.float64)
        if (cnt == 0).any():
            absent = [STAGE_NAMES[i] for i in range(N_CLASSES) if cnt[i] == 0]
            print(f"   [WARN] Classes absent from training set: {absent}",
                  flush=True)
        beta = float(args.class_weight_beta)
        assert beta >= 0.0, f"--class-weight-beta must be >= 0, got {beta:g}"
        p = np.maximum(cnt, 1.0) / max(cnt.sum(), 1.0)
        w = p ** (-beta)
        # Normalize weights so E_p[w] = 1 (beta=1 equals inverse-frequency weighting 1/(K*p_i)).
        w = w / float((p * w).sum())
        cap = float(args.class_weight_cap)
        if cap > 0:
            w = np.minimum(w, cap)
            w = w / float((p * w).sum())
        weight = torch.tensor(w, dtype=torch.float32, device=device)
        print(f"   Class weights (beta={beta:g}, cap={cap:g}, train dist "
              f"{np.round(p * 100, 1).tolist()}%): {np.round(w, 3).tolist()}",
              flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)

    def lr_lambda(e):
        if e < args.warmup_epochs:
            return (e + 1) / max(1, args.warmup_epochs)
        p = (e - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    rng = np.random.default_rng(args.seed)
    chunks = tr.chunks(args.seq_len)
    print(f"   Training chunks: {len(chunks)} (L={args.seq_len}, "
          f"{args.chunks_per_batch} chunks/step; lr={lr:g})", flush=True)

    aug_cfg = ({"scale": args.aug_scale, "noise": args.aug_noise,
                "cutout": args.aug_cutout} if args.aug else None)
    if aug_cfg:
        print(f"   Augmentation: scale={args.aug_scale} noise={args.aug_noise} "
              f"cutout={args.aug_cutout}", flush=True)
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None:
        print(f"   Weight EMA: decay={args.ema_decay}", flush=True)
    hist, best = [], {"val_acc": -1.0, "epoch": -1}
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(chunks))
        run_loss, run_correct, run_n, nb = 0.0, 0, 0, 0
        run_aux, n_aux = 0.0, 0
        run_ev, n_ev = 0.0, 0        # track auxiliary event loss for logging only
        for s in range(0, len(order), args.chunks_per_batch):
            items = [chunks[i] for i in order[s:s + args.chunks_per_batch]]
            if not items:
                continue
            xb, yb, mb, eb = make_batch(tr, items, device)
            if aug_cfg:
                xb = augment_batch(xb, mb, aug_cfg)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=use_amp):
                logits = model(xb, eb)
                if log_prior is not None:
                    # Balanced Softmax: add prior log-odds bias during training only.
                    logits = logits + (args.balanced_softmax * log_prior).to(logits.dtype)
                if args.focal_loss and args.focal_loss > 0:
                    ce = focal_cross_entropy(logits.reshape(-1, N_CLASSES),
                                             yb.reshape(-1), float(args.focal_loss),
                                             weight)
                else:
                    ce = F.cross_entropy(logits.reshape(-1, N_CLASSES),
                                         yb.reshape(-1), weight=weight,
                                         reduction="none",
                                         label_smoothing=args.label_smoothing)
                loss = (ce * mb.reshape(-1)).sum() / mb.sum().clamp(min=1)
                if model.event_loss is not None:
                    loss = loss + args.event_aux * model.event_loss
                    run_ev += float(model.event_loss.detach()); n_ev += 1
                if model.aux_loss is not None:
                    loss = loss + args.caf_aux_weight * model.aux_loss
                    run_aux += float(model.aux_loss.detach()); n_aux += 1
                if model.crf is not None:
                    # Compute CRF NLL in float32 for numerical stability, respecting valid mask.
                    loss = loss + args.crf_weight * model.crf.neg_log_likelihood(
                        logits.float(), yb, mb)
            if not torch.isfinite(loss):
                print(f"   [FATAL] Non-finite loss (ep{epoch} step{nb + 1}); aborting run",
                      flush=True)
                raise SystemExit(3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            with torch.no_grad():
                pred = logits.reshape(-1, N_CLASSES).argmax(-1)
                keep_pos = mb.reshape(-1) > 0
                run_correct += int(((pred == yb.reshape(-1)) & keep_pos).sum())
                run_n += int(keep_pos.sum())
            run_loss += float(loss.detach())
            nb += 1
            if nb % 100 == 0:
                print(f"   ep{epoch} [{nb} steps] loss={run_loss/nb:.4f} "
                      f"acc={run_correct/max(run_n, 1):.4f}", flush=True)
        sched.step()

        entry = {"epoch": epoch, "train_loss": round(run_loss / max(nb, 1), 5),
                 "train_acc": round(run_correct / max(run_n, 1), 5),
                 "minutes": round((time.time() - t_start) / 60, 1)}
        if n_aux:
            entry["aux_loss"] = round(run_aux / n_aux, 5)
        if n_ev:
            entry["event_loss"] = round(run_ev / n_ev, 5)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            if ema is not None:
                ema.apply(model)
            m = eval_store(model, va, device, use_amp, want_agg5=False)
            entry["val"] = {k: m[k] for k in
                            ("accuracy", "macro_f1", "kappa", "per_stage_recall", "n_epochs")}
            if m["accuracy"] > best["val_acc"]:
                best = {"val_acc": m["accuracy"], "epoch": epoch}
                ckpt = {"model": model.state_dict(), "epoch": epoch,
                        "val": entry["val"], "args": resolved, "init": init_info}
                tmp = out_dir / "best.pt.tmp"
                torch.save(ckpt, tmp)
                os.replace(tmp, out_dir / "best.pt")
            if ema is not None:
                ema.restore(model)
            print(f"   ep{epoch} loss={entry['train_loss']:.4f} "
                  f"train_acc={entry['train_acc']:.4f} val_acc={m['accuracy']:.4f} "
                  f"best={best['val_acc']:.4f}@{best['epoch']}", flush=True)
        hist.append(entry)
        tmp = out_dir / "history.json.tmp"
        tmp.write_text(json.dumps({"history": hist, "best": best}, indent=1,
                                  ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out_dir / "history.json")
        if epoch - best["epoch"] >= args.patience and best["epoch"] > 0:
            print(f"== Early stopping ({args.patience} epochs without improvement)", flush=True)
            break

    # Free training store before loading test set to reduce peak RAM usage.
    n_train_recs, n_train_ep = len(tr.recs), tr.n_epochs
    n_val_recs, n_val_ep = len(va.recs), va.n_epochs
    del tr

    # ---------------- Post-training checkpoint reload verification and test evaluation
    ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    val_recheck = eval_store(model, va, device, use_amp, want_agg5=False)
    d_val = val_recheck["accuracy"] - best["val_acc"]
    print(f"== Reload check: val_acc {best['val_acc']:.4f} -> "
          f"{val_recheck['accuracy']:.4f} (delta={d_val:+.6f})", flush=True)
    assert abs(d_val) < 1e-3, f"best.pt reload drift too large: delta={d_val:+.6f}"

    del va  # release validation store before loading test set

    test_recs = splits["test"][:2] if args.smoke else splits["test"]
    te = SeqStore(data_dir, test_recs, mods, eeg_extra_dir=extra,
                  eeg_extra_n=args.eeg_extra_n,
                  event_dir=ev_dir, **shuf)
    test_m = eval_store(model, te, device, use_amp, want_agg5=True)
    out = {"recipe": RECIPE_VERSION, "name": name, "modalities": mods,
           "init_a1": bool(args.init_a1), "init_info": init_info,
           "splits": {"file": str(splits_file), "seed": resolved["splits_seed"],
                      "n_test_records": len(te.recs),
                      "n_train_records": n_train_recs, "n_val_records": n_val_recs,
                      "n_train_epochs": n_train_ep, "n_val_epochs": n_val_ep},
           "test_metrics": test_m, "val_best": best,
           "val_recheck": {"accuracy": val_recheck["accuracy"],
                           "delta_vs_best": d_val},
           "epochs_ran": len(hist),
           "minutes_total": round((time.time() - t_start) / 60, 1),
           "args": resolved}
    tmp = out_dir / "eval_test.json.tmp"
    tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_dir / "eval_test.json")

    print(f"== Done: test acc={test_m['accuracy']:.4f} "
          f"(5-min agg {test_m['acc_5min_agg']['accuracy']:.4f}) "
          f"macroF1={test_m['macro_f1']:.4f} kappa={test_m['kappa']:.4f}; "
          f"best val={best['val_acc']:.4f}@ep{best['epoch']}; "
          f"elapsed {out['minutes_total']:.1f} min; output {out_dir}", flush=True)


if __name__ == "__main__":
    main()
