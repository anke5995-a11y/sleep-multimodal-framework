"""UCDDB (St. Vincent's University Hospital / University College Dublin) PSG loader.

Contains 25 overnight polysomnography recordings from subjects with suspected
sleep-disordered breathing:
    - EEG (C3A2, C4A1) and modified lead V2 ECG at 128 Hz
    - LeftEye, RightEye, and chin EMG at 64 Hz
    - Flow, ribcage, abdo, SpO2, Pulse, Sound, Sum, and BodyPos at 8 Hz

Annotations:
    - `{rec}_stage.txt`: one Rechtschaffen & Kales (R&K) stage code per 30 s epoch
      (0=Wake, 1=REM, 2=S1, 3=S2, 4=S3, 5=S4, 6=Artifact, 7=Indeterminate).
    - `{rec}_respevt.txt`: 3-line header followed by respiratory event entries
      (time-of-day, event type such as APNEA-O/M/C or HYP-O/M/C, duration in
      seconds, SpO2 nadir/drop, and PB/CS flags). Event timestamps are converted
      to in-recording offsets via `(t_event - t_start) mod 24 h`.

Implementation notes:
    - Uses pure-Python `edfio` to read `.rec` files, which store standard EDF data
      under a `.rec` extension.
    - Use `rk_to_labels()` to map R&K codes 4/5 (S3/S4) to N3 and 6/7 to U for
      cross-dataset AASM compatibility.
"""

import re
from datetime import datetime, timedelta
from pathlib import Path

import edfio
import numpy as np

# R&K stage codes -> standard labels (S3/S4 merged via rk_to_labels)
RK_TO_LABEL = {0: "W", 1: "R", 2: "N1", 3: "N2", 4: "N3", 5: "N4", 6: "U", 7: "U"}

# Respiratory event labels in UCDDB annotations
RESP_TYPES = {"APNEA-O", "APNEA-C", "APNEA-M", "HYP-O", "HYP-C", "HYP-M"}

_EV_RE = re.compile(r"^\s*(\d\d):(\d\d):(\d\d)\s+(\S+)\s+(.*)$")


def load_signals(rec_id: str, base_dir: Path) -> tuple[dict, dict]:
    """Load `{rec_id}.rec` (EDF) into `({channel_name: ndarray}, {channel_name: fs})`.

    Preserves original EDF channel labels (e.g., C3A2, C4A1, ECG, Flow, ribcage, abdo, SpO2).
    """
    path = Path(base_dir) / f"{rec_id}.rec"
    edf = edfio.read_edf(str(path))
    signals, fss = {}, {}
    for s in edf.signals:
        label = s.label.strip()
        signals[label] = np.asarray(s.data, dtype=float)
        fss[label] = float(s.sampling_frequency)
    return signals, fss


def load_stages(rec_id: str, base_dir: Path) -> np.ndarray:
    """Load `{rec_id}_stage.txt` as a 1D integer array of raw 30 s R&K stage codes."""
    path = Path(base_dir) / f"{rec_id}_stage.txt"
    return np.loadtxt(path, dtype=int).ravel()


def rk_to_labels(stages: np.ndarray, merge_n3: bool = True) -> np.ndarray:
    """Map R&K codes to standard stage labels; merges S3 and S4 into N3 when `merge_n3=True`."""
    labels = np.array([RK_TO_LABEL.get(int(s), "U") for s in stages], dtype=object)
    if merge_n3:
        labels[labels == "N4"] = "N3"
    return labels


def load_events(rec_id: str, base_dir: Path,
                start_datetime: datetime | None = None) -> list[dict]:
    """Parse `{rec_id}_respevt.txt` into event dicts with in-recording onset offsets (s).

    Returns a list of dicts with keys `{'type', 'onset_s', 'dur_s', 'desat_low', 'pbcs', 'raw'}`.
    """
    path = Path(base_dir) / f"{rec_id}_respevt.txt"
    if start_datetime is None:
        edf = edfio.read_edf(str(Path(base_dir) / f"{rec_id}.rec"))
        start_datetime = edf.startdatetime
    day0 = start_datetime.replace(hour=0, minute=0, second=0, microsecond=0)

    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _EV_RE.match(line)
        if not m:
            continue                                  # Skip header and blank lines
        hh, mm, ss, etype, rest = m.groups()
        t = day0 + timedelta(hours=int(hh), minutes=int(mm), seconds=int(ss))
        onset_s = (t - start_datetime).total_seconds() % 86400.0

        tokens = rest.split()
        dur, desat_low, pbcs = None, None, None
        nums = []
        for tok in tokens:
            if tok.upper() in ("PB", "CS"):
                pbcs = tok.upper()
                continue
            try:
                nums.append(float(tok))
            except ValueError:
                continue                              # Skip non-numeric placeholders (e.g. '-', '+')
        if nums:
            dur = nums[0]
            if len(nums) > 1:
                desat_low = nums[1]
        events.append({"type": etype, "onset_s": onset_s, "dur_s": dur,
                       "desat_low": desat_low, "pbcs": pbcs, "raw": line.rstrip()})
    return events


def load_record(rec_id: str, base_dir: Path) -> dict:
    """Load signals, sampling rates, stages, labels, events, start time, and duration for a record."""
    path = Path(base_dir) / f"{rec_id}.rec"
    edf = edfio.read_edf(str(path))
    signals, fss = {}, {}
    for s in edf.signals:
        label = s.label.strip()
        signals[label] = np.asarray(s.data, dtype=float)
        fss[label] = float(s.sampling_frequency)
    stages = load_stages(rec_id, base_dir)
    events = load_events(rec_id, base_dir, start_datetime=edf.startdatetime)
    return {"signals": signals, "fs": fss, "stages": stages,
            "stage_labels": rk_to_labels(stages), "events": events,
            "start_datetime": edf.startdatetime, "duration_s": float(edf.duration)}
