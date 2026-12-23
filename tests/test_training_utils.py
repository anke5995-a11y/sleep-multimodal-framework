"""Unit tests for StageNet augment_batch (3D/4D + padding + sync cutout) and CAF reflect padding."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "src" / "analysis"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_cross_attention_fusion as caf_mod  # noqa: E402
from train_sleep_staging import augment_batch  # noqa: E402


def test_augment_batch_4d_preserves_zero_padding_and_sync_cutout():
    torch.manual_seed(0)
    B, L, C, T = 4, 16, 6, 128
    xb = {
        "eeg": torch.randn(B, L, C, T),
        "resp": torch.randn(B, L, T),
    }
    mb = torch.ones(B, L)
    # Mark last 4 epochs of sample 0 as zero-padding
    mb[0, 12:] = 0.0
    xb["eeg"][0, 12:] = 0.0
    xb["resp"][0, 12:] = 0.0

    out = augment_batch(xb, mb, {"scale": 0.1, "noise": 0.05, "cutout": 0.25})
    assert out["eeg"].shape == (B, L, C, T)
    assert out["resp"].shape == (B, L, T)
    # Padding positions must stay strictly zero despite Gaussian noise
    assert float(out["eeg"][0, 12:].abs().max()) == 0.0
    assert float(out["resp"][0, 12:].abs().max()) == 0.0
    # Synchronized cutout: any valid epoch zeroed in resp must also be zeroed in eeg
    resp_zero = (out["resp"].abs().amax(dim=-1) == 0.0) & (mb > 0)
    eeg_zero = (out["eeg"].abs().amax(dim=(-1, -2)) == 0.0) & (mb > 0)
    assert torch.equal(resp_zero, eeg_zero)
    assert int(resp_zero.sum()) >= B  # at least 1 epoch cut per sample


def test_caf_handles_4d_multichannel_and_tail_padding_cleanly():
    torch.manual_seed(1)
    B, L, C, T = 2, 12, 6, 3840  # L=12 -> nb=2, pad=8 epochs
    model = caf_mod.CAF(feat_dim=32, gate_mods=("eeg",), block_epochs=10)
    hs = {"eeg": torch.randn(B, L, 32), "resp": torch.randn(B, L, 32)}
    eeg = torch.randn(B, L, C, T)
    resp = torch.randn(B, L, T)
    out_hs, c = model(hs, eeg, resp)
    assert c.shape == (B, L, 15)
    assert torch.isfinite(c).all()
    # Zero-initialized FiLM gate must start at exact identity
    assert torch.allclose(out_hs["eeg"], hs["eeg"], atol=1e-6)
