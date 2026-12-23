"""Shared I/O, signal processing, and statistical utilities."""
from .io import (
    atomic_save_npy,
    atomic_savez,
    atomic_write_json,
    atomic_write_text,
    load_json_safe,
    log,
)
from .signal import (
    band_power_1d,
    clean_1d,
    parse_hea_channels,
    read_mat_v4_channel,
    resample_official,
    resample_train,
    target_len,
    zscore,
    zscore_clip,
)
from .stats import (
    bootstrap_mean_ci,
    loso_jackknife,
    one_sample_stats,
    partial_spearman,
)

__all__ = [
    "atomic_save_npy",
    "atomic_savez",
    "atomic_write_json",
    "atomic_write_text",
    "load_json_safe",
    "log",
    "band_power_1d",
    "clean_1d",
    "parse_hea_channels",
    "read_mat_v4_channel",
    "resample_official",
    "resample_train",
    "target_len",
    "zscore",
    "zscore_clip",
    "bootstrap_mean_ci",
    "loso_jackknife",
    "one_sample_stats",
    "partial_spearman",
]
