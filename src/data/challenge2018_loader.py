"""PhysioNet Challenge 2018 (MGH) polysomnography data loader.

Dataset layout (13 channels, all sampled at 200 Hz):
    - 6 EEG channels: F3-M2, F4-M1, C3-M2, C4-M1, O1-M2, O2-M1 (uV)
    - EOG: E1-M2; Chin EMG: Chin1-Chin2 (uV)
    - Respiration: ABD, CHEST, AIRFLOW (uV)
    - SaO2 (%) and ECG (mV)

Annotations (WFDB `.arousal` files):
    - Sleep-stage change points: aux in {W, N1, N2, N3, R} aligned to 30 s epochs,
      carried forward until the next change point (leading unlabeled epochs -> U).
    - Paired event markers: `(<event_type>` opens and `<event_type>)` closes an
      event (e.g., resp_centralapnea, resp_obstructiveapnea, resp_hypopnea,
      arousal_rera, arousal_spontaneous).

Annotation note:
    Respiratory events are annotated under the arousal-associated convention
    rather than full AASM respiratory scoring; each record corresponds to one
    subject and one night.
"""

import re
from pathlib import Path

import numpy as np
import wfdb

FS = 200.0          # Native sampling rate across all channels (Hz)
EPOCH_S = 30.0      # Sleep-staging epoch duration (s)

# Sleep-stage integer encoding (U = unscored / unknown)
STAGE_TO_CODE = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "U": -1}
CODE_TO_STAGE = {v: k for k, v in STAGE_TO_CODE.items()}
KNOWN_STAGES = {"W", "N1", "N2", "N3", "R"}

EEG_CHANNELS = ["F3-M2", "F4-M1", "C3-M2", "C4-M1", "O1-M2", "O2-M1"]
RESP_CHANNELS = ["ABD", "CHEST", "AIRFLOW"]
ECG_CHANNEL = "ECG"

# Event open/close delimiters: leading '(' opens, trailing ')' closes
_OPEN_RE = re.compile(r"^\((.+)$")
_CLOSE_RE = re.compile(r"^(.+)\)$")


def _rec_name(rec_dir: Path) -> str:
    return Path(rec_dir).name


def load_signals(rec_dir: Path) -> dict:
    """Load `.hea`/`.mat` signals as `{channel_name: ndarray}` in physical units at 200 Hz.

    Note: Individual recordings may contain NaN segments due to sensor dropout.
    """
    rec_dir = Path(rec_dir)
    rec = wfdb.rdrecord(str(rec_dir / _rec_name(rec_dir)))
    return {name: np.asarray(rec.p_signal[:, i], dtype=float)
            for i, name in enumerate(rec.sig_name)}


def load_annotations(rec_dir: Path) -> tuple[list[tuple[int, str]], list[dict], list[str]]:
    """Parse WFDB `.arousal` annotations into stage changes, events, and orphan tokens.

    Returns:
        (stage_changes, events, unknown_tokens) where:
        - stage_changes: chronological list of `(sample_idx, stage_label)` tuples.
        - events: list of `{'type', 'onset', 'offset', 'dur_s'}` dicts (sample indices;
          `offset` and `dur_s` are None if unclosed at end of file).
        - unknown_tokens: sorted unique auxiliary labels matching neither stages nor events.
    """
    rec_dir = Path(rec_dir)
    ann = wfdb.rdann(str(rec_dir / _rec_name(rec_dir)), "arousal")

    stage_changes: list[tuple[int, str]] = []
    events: list[dict] = []
    unknown: list[str] = []
    open_stack: dict[str, list[int]] = {}

    for sample, aux in zip(ann.sample, ann.aux_note):
        s = int(sample)
        if aux in KNOWN_STAGES:
            stage_changes.append((s, aux))
            continue
        m_open = _OPEN_RE.match(aux)
        if m_open:
            open_stack.setdefault(m_open.group(1), []).append(s)
            continue
        m_close = _CLOSE_RE.match(aux)
        if m_close:
            name = m_close.group(1)
            queue = open_stack.get(name, [])
            if not queue:                      # Closing marker without matching open marker
                unknown.append(aux)
                continue
            onset = queue.pop(0)
            events.append({"type": name, "onset": onset,
                           "offset": s, "dur_s": (s - onset) / FS})
            continue
        unknown.append(aux)

    name = _rec_name(rec_dir)
    for evt_name, samples in open_stack.items():
        for s in samples:                      # Keep unclosed events and emit warning
            events.append({"type": evt_name, "onset": s, "offset": None, "dur_s": None})
            print(f"[warn] {name}: unclosed event {evt_name} at end of file (onset={s})")
    if unknown:
        print(f"[warn] {name}: {len(unknown)} orphan annotation tokens, e.g. {unknown[:5]}")

    events.sort(key=lambda e: e["onset"])
    return stage_changes, events, sorted(set(unknown))


def hypnogram_epochs(stage_changes: list[tuple[int, str]], sig_len: int) -> np.ndarray:
    """Convert stage change points into a 30 s epoch array of length `floor(sig_len / 6000)`.

    Epochs preceding the first stage change are labeled `U` (unscored).
    """
    n_epochs = int(sig_len // int(FS * EPOCH_S))
    epochs = np.full(n_epochs, STAGE_TO_CODE["U"], dtype=np.int8)
    for k, (sample, stage) in enumerate(stage_changes):
        start = int(sample // int(FS * EPOCH_S))
        end = (int(stage_changes[k + 1][0] // int(FS * EPOCH_S))
               if k + 1 < len(stage_changes) else n_epochs)
        epochs[start:min(end, n_epochs)] = STAGE_TO_CODE[stage]
    return epochs


def is_respiratory(evt: dict) -> bool:
    """Return True if an event is respiration-related (`resp_*` or RERA)."""
    return evt["type"].startswith("resp_") or "rera" in evt["type"]


def respiratory_events(events: list[dict]) -> list[dict]:
    return [e for e in events if is_respiratory(e) and e["dur_s"] is not None]


def load_record(rec_dir: Path) -> dict:
    """Load signals, sampling rate, 30 s hypnogram, stage changes, and events for a record."""
    rec_dir = Path(rec_dir)
    rec = wfdb.rdheader(str(rec_dir / _rec_name(rec_dir)))
    signals = load_signals(rec_dir)
    stage_changes, events, _ = load_annotations(rec_dir)
    hyp = hypnogram_epochs(stage_changes, rec.sig_len)
    return {"signals": signals, "fs": FS, "hypnogram": hyp,
            "stage_changes": stage_changes, "events": events}
