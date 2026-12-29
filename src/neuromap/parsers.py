"""EEG parsers supporting EDF/EDF+, BDF (24-bit), EEGLAB (.set/.fdt), BrainVision (.vhdr), FIF, and CSV.

Uses MNE-Python when installed for full OpenNeuro/BIDS format compatibility (.set, .vhdr, .bdf, .fif,
and BIDS *_events.tsv sidecars), with a built-in pure-NumPy fallback for standard EDF and CSV files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np

from .config import EVENT_COLOR_MAP, StimulusEvent, normalize_channel_name


MAX_FILE_BYTES = 250 * 1024 * 1024
MAX_SAMPLES_PER_CH = 240_000

try:
    import mne

    MNE_AVAILABLE = True
except Exception:
    MNE_AVAILABLE = False


@dataclass
class ParsedEEGFile:
    source_name: str
    format_name: str  # "EDF" | "BDF" | "SET" | "VHDR" | "FIF" | "CSV"
    sfreq: float
    channel_names: list[str]
    raw_channels: np.ndarray  # (C, T) float32 in µV
    n_samples: int
    duration: float
    events: list[StimulusEvent]


def generate_fallback_events(duration: float, sfreq: float) -> list[StimulusEvent]:
    """Generate alternating T0/T1/T0/T2 motor imagery cue events when none exist."""
    events: list[StimulusEvent] = []
    cycle = [("T0", 4.0), ("T1", 4.0), ("T0", 4.0), ("T2", 4.0)]
    curr_t = min(2.0, duration * 0.05)
    idx = 0
    while curr_t < duration - 2.0:
        eid, dur = cycle[idx % len(cycle)]
        end_t = min(duration, curr_t + dur)
        style = EVENT_COLOR_MAP.get(eid)
        events.append(
            StimulusEvent(
                event_id=eid,
                label=style.name if style else eid,
                start_time=curr_t,
                end_time=end_t,
                start_sample=int(curr_t * sfreq),
                end_sample=int(end_t * sfreq),
            )
        )
        curr_t += dur
        idx += 1
    return events


def _load_bids_events_tsv(eeg_path: Path, sfreq: float, n_samples: int, duration: float) -> list[StimulusEvent]:
    """Load optional BIDS *_events.tsv sidecar file located alongside an OpenNeuro EEG file."""
    stem = eeg_path.stem
    base = re.sub(r"_eeg$", "", stem)
    candidates = [
        eeg_path.with_name(f"{base}_events.tsv"),
        eeg_path.with_name(f"{stem}_events.tsv"),
    ]
    tsv_path = next((c for c in candidates if c.is_file()), None)
    if tsv_path is None:
        return []

    events: list[StimulusEvent] = []
    try:
        lines = [ln.strip() for ln in tsv_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if len(lines) < 2:
            return []
        headers = [h.strip().lower() for h in lines[0].split("\t")]
        if "onset" not in headers:
            return []
        onset_i = headers.index("onset")
        dur_i = headers.index("duration") if "duration" in headers else -1
        type_i = headers.index("trial_type") if "trial_type" in headers else (headers.index("value") if "value" in headers else -1)

        for line in lines[1:]:
            parts = line.split("\t")
            if onset_i >= len(parts):
                continue
            try:
                onset = float(parts[onset_i])
            except ValueError:
                continue
            if not (0.0 <= onset < duration):
                continue
            dur = 2.0
            if dur_i >= 0 and dur_i < len(parts):
                try:
                    d = float(parts[dur_i])
                    if np.isfinite(d) and d > 0.1:
                        dur = d
                except ValueError:
                    pass
            desc = parts[type_i].strip() if (type_i >= 0 and type_i < len(parts)) else "T0"
            eid = desc if desc in EVENT_COLOR_MAP else ("T1" if desc.upper().startswith("T1") else ("T2" if desc.upper().startswith("T2") else "T0"))
            end_t = min(duration, onset + max(0.5, dur))
            events.append(
                StimulusEvent(
                    event_id=eid,
                    label=desc or eid,
                    start_time=onset,
                    end_time=end_t,
                    start_sample=max(0, int(round(onset * sfreq))),
                    end_sample=min(n_samples, int(round(end_t * sfreq))),
                )
            )
    except Exception:
        return []
    return events


def _parse_with_mne(path: Path) -> ParsedEEGFile:
    """Load EEGLAB (.set), BrainVision (.vhdr), BDF (.bdf), FIF (.fif), or EDF via MNE-Python."""
    if not MNE_AVAILABLE:
        raise ValueError(
            f"Opening '{path.suffix}' files requires MNE-Python. "
            "Install it with: pip install mne"
        )

    low = path.name.lower()
    if low.endswith(".set"):
        raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose=False)
        fmt = "SET"
    elif low.endswith(".vhdr"):
        raw = mne.io.read_raw_brainvision(str(path), preload=True, verbose=False)
        fmt = "VHDR"
    elif low.endswith(".bdf"):
        raw = mne.io.read_raw_bdf(str(path), preload=True, verbose=False)
        fmt = "BDF"
    elif low.endswith(".fif"):
        raw = mne.io.read_raw_fif(str(path), preload=True, verbose=False)
        fmt = "FIF"
    else:
        raw = mne.io.read_raw_edf(str(path), preload=True, verbose=False)
        fmt = "EDF"

    eeg_picks = mne.pick_types(raw.info, eeg=True, meg=False, stim=False, eog=False, emg=False, exclude=[])
    if len(eeg_picks) == 0:
        eeg_picks = np.arange(min(64, len(raw.ch_names)))
    eeg_picks = eeg_picks[:64]

    sfreq = float(raw.info["sfreq"])
    n_samples = min(raw.n_times, MAX_SAMPLES_PER_CH)
    data = raw.get_data(picks=eeg_picks, stop=n_samples) * 1e6  # MNE uses Volts -> µV
    channel_names = [normalize_channel_name(raw.ch_names[int(i)]) for i in eeg_picks]
    duration = n_samples / max(1.0, sfreq)

    # Extract annotations from file first, then BIDS *_events.tsv sidecar
    events: list[StimulusEvent] = []
    if raw.annotations is not None and len(raw.annotations) > 0:
        for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
            onset_f = float(onset)
            if not (0.0 <= onset_f < duration):
                continue
            d_str = str(desc).strip()
            eid = d_str if d_str in EVENT_COLOR_MAP else ("T1" if d_str.startswith("T1") else ("T2" if d_str.startswith("T2") else "T0"))
            end_t = min(duration, onset_f + max(0.5, float(dur) if dur > 0 else 2.5))
            events.append(
                StimulusEvent(
                    event_id=eid,
                    label=EVENT_COLOR_MAP[eid].name if eid in EVENT_COLOR_MAP else d_str,
                    start_time=onset_f,
                    end_time=end_t,
                    start_sample=max(0, int(round(onset_f * sfreq))),
                    end_sample=min(n_samples, int(round(end_t * sfreq))),
                )
            )
    if not events:
        events = _load_bids_events_tsv(path, sfreq, n_samples, duration)
    if not events:
        events = generate_fallback_events(duration, sfreq)

    return ParsedEEGFile(
        source_name=path.name,
        format_name=fmt,
        sfreq=sfreq,
        channel_names=channel_names,
        raw_channels=np.asarray(data, dtype=np.float32),
        n_samples=n_samples,
        duration=duration,
        events=events,
    )


def parse_edf_file(path: Path) -> ParsedEEGFile:
    """Parse standard EDF / EDF+ binary file into microvolt (C, T) array + TAL events."""
    raw_bytes = path.read_bytes()
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise ValueError("EDF file exceeds 250 MB safety limit.")
    if len(raw_bytes) < 512:
        raise ValueError("Invalid EDF file: too small to contain an EDF header.")

    def read_ascii(start: int, length: int) -> str:
        return raw_bytes[start : start + length].decode("latin1", errors="ignore").strip()

    header_bytes = int(read_ascii(184, 8) or 0)
    num_records_raw = int(read_ascii(236, 8) or -1)
    record_duration = float(read_ascii(244, 8) or 0.0)
    num_signals = int(read_ascii(252, 4) or 0)

    if num_signals <= 0 or num_signals > 256 or header_bytes < 256:
        raise ValueError("Malformed EDF header: invalid channel or header byte count.")
    if record_duration <= 0.0:
        raise ValueError("Malformed EDF header: invalid data record duration.")

    ns = num_signals
    offset = 256
    labels = [read_ascii(offset + i * 16, 16) for i in range(ns)]
    offset += ns * 16 + ns * 80
    phys_dims = [read_ascii(offset + i * 8, 8) for i in range(ns)]
    offset += ns * 8
    phys_mins = [float(read_ascii(offset + i * 8, 8) or -100.0) for i in range(ns)]
    offset += ns * 8
    phys_maxs = [float(read_ascii(offset + i * 8, 8) or 100.0) for i in range(ns)]
    offset += ns * 8
    dig_mins = [float(read_ascii(offset + i * 8, 8) or -32768.0) for i in range(ns)]
    offset += ns * 8
    dig_maxs = [float(read_ascii(offset + i * 8, 8) or 32767.0) for i in range(ns)]
    offset += ns * 8 + ns * 80
    samples_per_record = [int(read_ascii(offset + i * 8, 8) or 0) for i in range(ns)]

    bytes_per_record = sum(s * 2 for s in samples_per_record)
    if bytes_per_record <= 0:
        raise ValueError("Malformed EDF file: zero samples per record.")

    available_bytes = max(0, len(raw_bytes) - header_bytes)
    max_records = available_bytes // bytes_per_record
    total_records = min(num_records_raw, max_records) if num_records_raw > 0 else max_records
    if total_records <= 0:
        raise ValueError("EDF file contains no readable data records.")

    eeg_indices: list[int] = []
    ann_index = -1
    for i in range(ns):
        if "annotation" in labels[i].lower():
            ann_index = i
        elif samples_per_record[i] > 0:
            eeg_indices.append(i)

    if not eeg_indices:
        raise ValueError("No EEG signal channels found in EDF file.")

    primary_spr = samples_per_record[eeg_indices[0]]
    sfreq = primary_spr / record_duration
    recs_to_read = min(total_records, max(1, MAX_SAMPLES_PER_CH // max(1, primary_spr)))
    n_samples = recs_to_read * primary_spr

    kept_indices = [idx for idx in eeg_indices if samples_per_record[idx] == primary_spr][:64]
    channel_names = [normalize_channel_name(labels[idx]) for idx in kept_indices]
    raw_channels = np.zeros((len(kept_indices), n_samples), dtype=np.float32)

    gains: list[tuple[float, float]] = []
    for idx in kept_indices:
        dig_span = (dig_maxs[idx] - dig_mins[idx]) or 1.0
        phys_span = (phys_maxs[idx] - phys_mins[idx]) or 1.0
        dim = phys_dims[idx].lower()
        unit_scale = 1e6 if dim in ("v", "volt", "volts") else (1e3 if dim == "mv" else 1.0)
        slope = (phys_span / dig_span) * unit_scale
        intercept = (phys_mins[idx] - (phys_span / dig_span) * dig_mins[idx]) * unit_scale
        gains.append((slope, intercept))

    kept_map = {sig_idx: out_idx for out_idx, sig_idx in enumerate(kept_indices)}
    events: list[StimulusEvent] = []
    tal_re = re.compile(r"([+-]\d+(?:\.\d+)?)(?:\x15(\d+(?:\.\d+)?))?\x14([^\x14\x00]+)")

    cursor = header_bytes
    for r in range(recs_to_read):
        for sig_idx in range(ns):
            spr = samples_per_record[sig_idx]
            sig_bytes = spr * 2
            if cursor + sig_bytes > len(raw_bytes):
                break
            out_idx = kept_map.get(sig_idx)
            if out_idx is not None:
                slope, intercept = gains[out_idx]
                vals = np.frombuffer(raw_bytes, dtype="<i2", count=spr, offset=cursor)
                raw_channels[out_idx, r * spr : (r + 1) * spr] = vals.astype(np.float32) * slope + intercept
            elif sig_idx == ann_index:
                tal_str = raw_bytes[cursor : cursor + sig_bytes].decode("latin1", errors="ignore")
                for m in tal_re.finditer(tal_str):
                    onset = float(m.group(1))
                    dur = float(m.group(2)) if m.group(2) else 3.5
                    desc = m.group(3).strip()
                    if desc and 0.0 <= onset < recs_to_read * record_duration:
                        eid = desc if desc in EVENT_COLOR_MAP else ("T1" if desc.startswith("T1") else ("T2" if desc.startswith("T2") else "T0"))
                        end_t = min(recs_to_read * record_duration, onset + max(0.5, dur))
                        style = EVENT_COLOR_MAP.get(eid)
                        events.append(
                            StimulusEvent(
                                event_id=eid,
                                label=style.name if style else desc,
                                start_time=onset,
                                end_time=end_t,
                                start_sample=max(0, int(round(onset * sfreq))),
                                end_sample=min(n_samples, int(round(end_t * sfreq))),
                            )
                        )
            cursor += sig_bytes

    duration = n_samples / sfreq
    if not events:
        events = _load_bids_events_tsv(path, sfreq, n_samples, duration)
    return ParsedEEGFile(
        source_name=path.name,
        format_name="EDF",
        sfreq=sfreq,
        channel_names=channel_names,
        raw_channels=raw_channels,
        n_samples=n_samples,
        duration=duration,
        events=events if events else generate_fallback_events(duration, sfreq),
    )


def parse_csv_file(path: Path) -> ParsedEEGFile:
    """Parse headered or raw multi-channel CSV/TSV EEG file into microvolts."""
    low_name = path.name.lower()
    if any(tag in low_name for tag in ("_channels.tsv", "_events.tsv", "_electrodes.tsv", "participants.tsv")):
        raise ValueError(
            f"'{path.name}' is a BIDS metadata file, not an EEG recording. "
            "Please select the .set, .vhdr, .edf, .bdf, or .fif file instead."
        )

    text = path.read_text(encoding="utf-8", errors="ignore")
    if len(text) > MAX_FILE_BYTES:
        raise ValueError("CSV file exceeds 250 MB safety limit.")

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith(("%", "#"))
    ]
    if len(lines) < 16:
        raise ValueError("CSV file has too few rows (need at least 16 rows).")

    delimiter = "\t" if "\t" in lines[0] else ","
    first_cols = [c.strip() for c in lines[0].split(delimiter)]

    def _is_num(s: str) -> bool:
        try:
            float(s)
            return True
        except ValueError:
            return False

    has_header = any(not _is_num(c) for c in first_cols)
    header_cols = first_cols if has_header else [f"Ch{i + 1}" for i in range(len(first_cols))]
    data_start = 1 if has_header else 0
    max_rows = min(len(lines) - data_start, MAX_SAMPLES_PER_CH)

    time_col = -1
    sig_cols: list[int] = []
    ch_names: list[str] = []
    for idx, col in enumerate(header_cols):
        low = col.lower()
        if low in ("time", "time_sec", "timestamp", "t"):
            time_col = idx
        elif low in ("sample", "sample_index", "index", "marker", "event"):
            continue
        elif len(sig_cols) < 64:
            sig_cols.append(idx)
            ch_names.append(normalize_channel_name(col))

    if not sig_cols:
        raise ValueError("No numeric EEG channel columns found in CSV file.")

    raw_channels = np.zeros((len(sig_cols), max_rows), dtype=np.float32)
    times: list[float] = []
    for r in range(max_rows):
        parts = lines[data_start + r].split(delimiter)
        if time_col >= 0 and time_col < len(parts):
            try:
                times.append(float(parts[time_col]))
            except ValueError:
                pass
        for c, col_idx in enumerate(sig_cols):
            if col_idx < len(parts):
                try:
                    val = float(parts[col_idx])
                    raw_channels[c, r] = val if np.isfinite(val) else 0.0
                except ValueError:
                    raw_channels[c, r] = 0.0

    peak_abs = float(np.max(np.abs(raw_channels))) if raw_channels.size else 0.0
    if 0.0 < peak_abs < 0.01:
        raw_channels *= 1e6

    sfreq = 160.0
    if len(times) >= 2 and times[-1] > times[0]:
        est = (max_rows - 1) / (times[-1] - times[0])
        if 32.0 <= est <= 2048.0:
            sfreq = float(round(est))

    duration = max_rows / sfreq
    return ParsedEEGFile(
        source_name=path.name,
        format_name="CSV",
        sfreq=sfreq,
        channel_names=ch_names,
        raw_channels=raw_channels,
        n_samples=max_rows,
        duration=duration,
        events=generate_fallback_events(duration, sfreq),
    )


def parse_eeg_file(path: Path | str) -> ParsedEEGFile:
    """Dispatch .edf, .edf+, .bdf, .set, .vhdr, .fif, or .csv EEG file parsing."""
    p = Path(path)
    low = p.name.lower()
    if low.endswith((".set", ".vhdr", ".bdf", ".fif")):
        return _parse_with_mne(p)
    if low.endswith((".edf", ".edf+")):
        return parse_edf_file(p)
    if low.endswith((".csv", ".txt")):
        return parse_csv_file(p)
    if low.endswith(".tsv"):
        return parse_csv_file(p)
    raise ValueError(
        "Unsupported file format. Open an .edf, .edf+, .bdf, .set (EEGLAB), "
        ".vhdr (BrainVision), .fif, or .csv EEG recording."
    )
