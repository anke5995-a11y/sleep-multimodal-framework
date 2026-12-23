"""Crash-safe atomic I/O and logging helpers (Windows / NTFS safe)."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, p)
    return p


def atomic_write_json(path: Path | str, obj: Any, indent: int = 2) -> Path:
    text = json.dumps(obj, indent=indent, ensure_ascii=False)
    return atomic_write_text(path, text, encoding="utf-8")


def load_json_safe(path: Path | str, default: Any = None) -> Any:
    """Read JSON; if corrupted (e.g. NUL bytes after power loss), back it up and return default."""
    p = Path(path)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        bak = p.with_name(f"{p.name}.corrupt_{int(time.time())}")
        try:
            shutil.copy2(p, bak)
        except Exception:
            pass
        return default


def atomic_save_npy(path: Path | str, arr: np.ndarray) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, p)
    return p


def atomic_savez(path: Path | str, compressed: bool = True, **arrays: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        if compressed:
            np.savez_compressed(f, **arrays)
        else:
            np.savez(f, **arrays)
    os.replace(tmp, p)
    return p
