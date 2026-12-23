"""ISRUC-Sleep (NEMAR BIDS nm000111) Cohort I downloader.

Downloads all files for Cohort I (sub-I001..sub-I100, ~12-14 GB) in three steps:
  1) Recursively query the NEMAR JSON directory API to build an aria2 input
     manifest with expected server file sizes;
  2) Download files with aria2c (resumable segmented transfers following
     CDN redirects);
  3) Verify that every file exists, matches the expected server size, and
     leaves no residual `.aria2` control files.

Exit code 0 indicates all files are downloaded and verified. Safe to re-run
idempotently to resume partial transfers.
"""

import http.client
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "raw" / "isruc_bids"
BASE = "https://data.nemar.org/nm000111/v1.0.1/"
UA = {"User-Agent": "Mozilla/5.0 (sleep-research; python-urllib)"}
import shutil
ARIA = os.environ.get("ARIA2C_PATH") or shutil.which("aria2c") or "aria2c"
SCOPE = [f"sub-I{i:03d}" for i in range(1, 101)]   # Cohort I (100 subjects)


_conn = None   # Reuse a single keep-alive HTTPS connection across directory API
               # queries; reconnect with backoff on any failure.


def api(path: str) -> dict:
    """Fetch a directory JSON listing with connection reuse and backoff retries."""
    global _conn
    url_path = "/nm000111/v1.0.1/" + (path + "/" if path else "")
    last = None
    for k in range(4):
        try:
            if _conn is None:
                _conn = http.client.HTTPSConnection("data.nemar.org", timeout=90)
            _conn.request("GET", url_path, headers=UA)
            r = _conn.getresponse()
            data = r.read()
            if r.status != 200:
                raise IOError(f"HTTP {r.status} for {url_path}")
            return json.loads(data.decode("utf-8"))
        except Exception as e:
            last = e
            try:
                _conn.close()
            except Exception:
                pass
            _conn = None
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"Directory API failed for {url_path}: {last}")


def walk(path: str, files: list) -> None:
    for c in api(path)["children"]:
        p = f"{path}/{c['name']}" if path else c["name"]
        if c["kind"] == "dir":
            walk(p, files)
        elif c["kind"] == "file":
            files.append((p, int(c["size"])))


def main() -> int:
    if not Path(ARIA).exists():
        print(f"aria2c not found: {ARIA}")
        return 1

    # 1) Build manifest (all files and expected server sizes)
    files: list[tuple[str, int]] = []
    for idx, sub in enumerate(SCOPE, 1):
        walk(sub, files)
        if idx % 20 == 0:
            print(f"  walked {idx}/{len(SCOPE)} subjects ({len(files)} files)",
                  flush=True)
    n_sub = {p.split("/")[0] for p, _ in files}
    if len(n_sub) != len(SCOPE):
        print(f"Incomplete manifest: only reached {len(n_sub)}/{len(SCOPE)} subjects, aborting")
        return 1
    total_gb = sum(s for _, s in files) / 1e9
    print(f"Manifest: {len(files)} files / {total_gb:.2f} GB (server reported)", flush=True)

    manifest = DEST / "_aria2_isruc.txt"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for p, _ in files:
        lines.append(BASE + p)
        lines.append(f"  dir={(DEST / Path(p).parent).as_posix()}")
        lines.append(f"  out={Path(p).name}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    for p, _ in files:                       # Pre-create target directories
        (DEST / Path(p).parent).mkdir(parents=True, exist_ok=True)

    # 2) Run aria2c with resumable segmented downloads
    import certifi
    cmd = [ARIA, "--no-conf", f"--ca-certificate={certifi.where()}",
           "-i", str(manifest), "-c",
           "-j", "8", "-x", "16", "-s", "16", "-k", "1M",
           "--file-allocation=none", "--auto-file-renaming=false",
           "--max-tries=10", "--retry-wait=3",
           f"--log={DEST / '_aria2_isruc.log'}", "--log-level=notice",
           "--console-log-level=warn", "--summary-interval=60"]
    rc = subprocess.run(cmd).returncode
    print(f"aria2c exit={rc}", flush=True)

    # 3) Verify file sizes against server metadata and check for residual .aria2 files
    missing, bad = [], []
    for p, size in files:
        fp = DEST / p
        if not fp.exists():
            missing.append(p)
        elif fp.stat().st_size != size:
            bad.append((p, fp.stat().st_size, size))
    marks = [str(x.relative_to(DEST)) for x in DEST.rglob("*.aria2")]
    print(f"Verification: missing={len(missing)}, size_mismatch={len(bad)}, residual_.aria2={len(marks)}",
          flush=True)
    for p in missing[:5]:
        print(f"  MISSING {p}")
    for p, got, want in bad[:5]:
        print(f"  SIZE {p}: {got} != {want}")
    for m in marks[:5]:
        print(f"  MARK {m}")
    if missing or bad or marks:
        return 1
    print("ISRUC download complete and verified.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
