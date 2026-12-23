"""Parallel chunked downloader for large PhysioNet files using HTTP Range requests.

Downloads files in parallel byte-range chunks with per-chunk retries, writing
to a temporary `.part` file and renaming atomically upon completion so
interrupted transfers never leave corrupted targets. Standard library only.
"""

import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (sleep-research; python-urllib)"}
CHUNK = 4 << 20     # 4 MB per chunk
THREADS = 16        # Concurrent range-request workers
RETRIES = 3
TIMEOUT = 300


def _get_size(url: str) -> int:
    req = urllib.request.Request(url, headers=UA, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def _read_range(url: str, lo: int, hi: int) -> bytes:
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={lo}-{hi}"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        data = r.read()
    want = hi - lo + 1
    if len(data) != want:
        raise IOError(f"Short read: {len(data)}/{want} bytes")
    return data


def download_file(url: str, dest: Path, force: bool = False,
                  threads: int = THREADS) -> int:
    """Download `url` to `dest`; skip if non-empty unless `force=True`. Returns bytes downloaded."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  Skip (exists): {dest.name}")
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = _get_size(url)
    tmp = dest.with_name(dest.name + ".part")
    if tmp.exists():
        tmp.unlink()

    if size <= 2 * CHUNK:                     # Small files: single stream
        req = urllib.request.Request(url, headers=UA)
        n = 0
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                n += len(chunk)
        tmp.replace(dest)
        print(f"    {n / 1e6:.1f} MB")
        return n

    with open(tmp, "wb") as f:                # Pre-allocate output file
        f.truncate(size)
    ranges = [(lo, min(lo + CHUNK - 1, size - 1)) for lo in range(0, size, CHUNK)]

    def job(rg: tuple[int, int]) -> int:
        lo, hi = rg
        last: Exception | None = None
        for k in range(RETRIES):
            try:
                data = _read_range(url, lo, hi)
                with open(tmp, "r+b") as f:
                    f.seek(lo)
                    f.write(data)
                return len(data)
            except Exception as e:            # Transient network error: backoff and retry
                last = e
                time.sleep(2 * (k + 1))
        raise RuntimeError(f"Chunk {lo}-{hi} failed after {RETRIES} retries: {last}")

    done = 0
    with ThreadPoolExecutor(threads) as ex:
        for fut in as_completed([ex.submit(job, rg) for rg in ranges]):
            done += fut.result()
            print(f"    {done / 1e6:6.1f}/{size / 1e6:.1f} MB", flush=True)
    tmp.replace(dest)
    return size
