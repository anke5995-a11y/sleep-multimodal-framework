"""Unit tests for atomic I/O, OLS EOG/EMG orthogonalization, and synthetic offset shift slope."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audit_event_locked_controls import _ols_regress_out  # noqa: E402
from utils.io import atomic_save_npy, atomic_savez, atomic_write_json, load_json_safe  # noqa: E402


def test_atomic_io_and_corrupt_json_backup(tmp_path: Path):
    jp = tmp_path / "res.json"
    atomic_write_json(jp, {"ok": True, "val": 42})
    assert load_json_safe(jp) == {"ok": True, "val": 42}
    assert not (tmp_path / "res.json.tmp").exists()

    # Corrupt file with NUL bytes -> load_json_safe returns default and creates backup
    jp.write_bytes(b"\x00\x00\x00")
    assert load_json_safe(jp, default={"fallback": 1}) == {"fallback": 1}
    assert len(list(tmp_path.glob("res.json.corrupt_*"))) == 1

    np_p = tmp_path / "arr.npy"
    arr = np.arange(10, dtype=np.float32)
    atomic_save_npy(np_p, arr)
    assert np.array_equal(np.load(np_p), arr)

    npz_p = tmp_path / "pack.npz"
    atomic_savez(npz_p, a=arr, b=arr * 2)
    z = np.load(npz_p)
    assert np.array_equal(z["b"], arr * 2)


def test_ols_regress_out_orthogonalizes_to_machine_precision():
    rng = np.random.default_rng(99)
    n = 50000
    eog = rng.normal(size=n)
    emg = rng.normal(size=n)
    pure_eeg = rng.normal(size=n)
    contaminated = pure_eeg + 2.5 * eog - 1.3 * emg + 0.7
    cleaned, max_r = _ols_regress_out(contaminated, [eog, emg])
    assert max_r < 1e-10
    assert np.corrcoef(cleaned, pure_eeg)[0, 1] > 0.999
