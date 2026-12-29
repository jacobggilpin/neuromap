"""Asynchronous EEG-BIDS session recorder and full SHA-256 provenance manifest."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import platform
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any, Sequence

import mne
import numpy as np


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for mod_name in ("numpy", "scipy", "sklearn", "mne", "joblib", "PyQt5", "pyvista"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            versions[mod_name] = "not-installed"
    return versions


class BIDSSessionRecorder:
    """Non-blocking EEG-BIDS session writer with bounded queue and provenance manifest."""

    def __init__(
        self,
        output_root: str | Path,
        subject: str = "01",
        session: str = "01",
        task: str = "motorimagery",
        sfreq: float = 160.0,
        channel_names: Sequence[str] = (),
        power_line_freq: float = 60.0,
        eeg_reference: str = "unknown",
        software_filters: dict[str, Any] | None = None,
        bad_channels: Sequence[str] = (),
        model_path: str | Path | None = None,
        queue_maxsize: int = 256,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.output_root = Path(output_root)
        self.subject = str(subject).removeprefix("sub-")
        self.session = str(session).removeprefix("ses-")
        self.task = str(task).removeprefix("task-")
        self.sfreq = float(sfreq)
        self.channel_names = list(channel_names)
        self.power_line_freq = float(power_line_freq)
        self.eeg_reference = eeg_reference
        self.software_filters = software_filters or {}
        self.bad_channels = set(bad_channels)
        self.model_path = Path(model_path) if model_path is not None else None
        self.metadata = dict(metadata or {})

        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=max(1, int(queue_maxsize)))
        self._thread: threading.Thread | None = None
        self._running = False
        self._dropped_items = 0
        self._lock = threading.Lock()

        self._eeg_chunks: list[np.ndarray] = []
        self._events: list[dict[str, Any]] = []
        self._predictions: list[dict[str, Any]] = []

    @property
    def dropped_items(self) -> int:
        with self._lock:
            return self._dropped_items

    @property
    def is_recording(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._writer_loop, name="neuromap-bids-writer", daemon=True)
        self._thread.start()

    def _enqueue(self, kind: str, payload: Any) -> bool:
        if not self._running:
            return False
        try:
            self._queue.put_nowait((kind, payload))
            return True
        except queue.Full:
            with self._lock:
                self._dropped_items += 1
            return False

    def push_eeg(self, samples_v: np.ndarray) -> bool:
        """Enqueue a (C, T) EEG block in Volts without blocking the caller."""
        return self._enqueue("eeg", np.asarray(samples_v, dtype=np.float64).copy())

    def push_event(self, onset_sec: float, duration_sec: float, trial_type: str, value: str = "") -> bool:
        """Enqueue a stimulus/annotation event."""
        return self._enqueue(
            "event",
            {
                "onset": float(onset_sec),
                "duration": float(duration_sec),
                "trial_type": str(trial_type),
                "value": str(value),
            },
        )

    def push_prediction(
        self,
        timestamp_sec: float,
        label: str,
        confidence: float,
        latency_ms: float,
        abstained: bool = False,
        stream_epoch: int = 0,
        decoder_id: str = "",
    ) -> bool:
        """Enqueue a live decoder prediction tuple."""
        return self._enqueue(
            "prediction",
            {
                "timestamp_sec": float(timestamp_sec),
                "label": str(label),
                "confidence": float(confidence),
                "latency_ms": float(latency_ms),
                "abstained": bool(abstained),
                "stream_epoch": int(stream_epoch),
                "decoder_id": str(decoder_id),
            },
        )

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            kind, payload = item
            try:
                if kind == "eeg":
                    self._eeg_chunks.append(payload)
                elif kind == "event":
                    self._events.append(payload)
                elif kind == "prediction":
                    self._predictions.append(payload)
            finally:
                self._queue.task_done()

    def stop_and_flush(self) -> Path:
        """Drain queued items, close writer thread, and write complete EEG-BIDS layout."""
        if self._running:
            self._running = False
            # Block only on the sentinel push during graceful shutdown
            self._queue.put(None)  # type: ignore[arg-type]
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None

        return self._write_bids_dataset()

    def _write_bids_dataset(self) -> Path:
        sub_prefix = f"sub-{self.subject}"
        ses_prefix = f"ses-{self.session}"
        base_name = f"{sub_prefix}_{ses_prefix}_task-{self.task}"

        eeg_dir = self.output_root / sub_prefix / ses_prefix / "eeg"
        deriv_dir = self.output_root / "derivatives" / "neuromap"
        eeg_dir.mkdir(parents=True, exist_ok=True)
        deriv_dir.mkdir(parents=True, exist_ok=True)

        # Concatenate all EEG chunks (lossless float64 -> FIF)
        if self._eeg_chunks:
            data = np.concatenate(self._eeg_chunks, axis=1)
        else:
            n_ch = len(self.channel_names) or 64
            data = np.zeros((n_ch, 0), dtype=np.float64)

        ch_names = self.channel_names if self.channel_names else [f"EEG{i:03d}" for i in range(data.shape[0])]
        n_samples = int(data.shape[1])
        duration_sec = n_samples / self.sfreq if self.sfreq > 0.0 else 0.0

        eeg_fif_path = eeg_dir / f"{base_name}_eeg.fif"
        info = mne.create_info(ch_names=ch_names, sfreq=self.sfreq, ch_types=["eeg"] * len(ch_names))
        info["bads"] = [ch for ch in ch_names if ch in self.bad_channels]
        raw = mne.io.RawArray(data, info, verbose=False)
        raw.save(eeg_fif_path, overwrite=True, verbose=False)

        # dataset_description.json
        (self.output_root / "dataset_description.json").write_text(
            json.dumps(
                {
                    "Name": "Neuromap EEG-BIDS Session",
                    "BIDSVersion": "1.9.0",
                    "DatasetType": "raw",
                    "GeneratedBy": [{"Name": "Neuromap", "Version": "0.5.0"}],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # participants.tsv
        with (self.output_root / "participants.tsv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["participant_id"])
            writer.writerow([sub_prefix])

        # *_eeg.json
        eeg_json_path = eeg_dir / f"{base_name}_eeg.json"
        eeg_json_path.write_text(
            json.dumps(
                {
                    "TaskName": self.task,
                    "SamplingFrequency": self.sfreq,
                    "PowerLineFrequency": self.power_line_freq,
                    "EEGReference": self.eeg_reference,
                    "EEGChannelCount": len(ch_names),
                    "RecordingDuration": round(duration_sec, 6),
                    "SoftwareFilters": self.software_filters or "n/a",
                    "ManufacturersModelName": "Neuromap Workstation",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # *_channels.tsv
        with (eeg_dir / f"{base_name}_channels.tsv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["name", "type", "units", "sampling_frequency", "status", "status_description"])
            for ch in ch_names:
                is_bad = ch in self.bad_channels
                writer.writerow([
                    ch,
                    "EEG",
                    "V",
                    f"{self.sfreq:.3f}",
                    "bad" if is_bad else "good",
                    "flagged by SQI" if is_bad else "n/a",
                ])

        # *_events.tsv
        with (eeg_dir / f"{base_name}_events.tsv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["onset", "duration", "trial_type", "value"])
            for ev in self._events:
                writer.writerow([f"{ev['onset']:.6f}", f"{ev['duration']:.6f}", ev["trial_type"], ev["value"]])

        # derivatives/neuromap/*_predictions.tsv
        pred_path = deriv_dir / f"{base_name}_predictions.tsv"
        with pred_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["timestamp_sec", "label", "confidence", "latency_ms", "abstained", "stream_epoch", "decoder_id"])
            for pr in self._predictions:
                writer.writerow([
                    f"{pr['timestamp_sec']:.6f}",
                    pr["label"],
                    f"{pr['confidence']:.6f}",
                    f"{pr['latency_ms']:.4f}",
                    str(pr["abstained"]).lower(),
                    pr["stream_epoch"],
                    pr["decoder_id"],
                ])

        # provenance.json
        provenance = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "git_commit": _git_commit_sha(),
            "versions": _package_versions(),
            "eeg_file": str(eeg_fif_path.relative_to(self.output_root)),
            "eeg_sha256": _sha256_file(eeg_fif_path),
            "decoder_model_path": str(self.model_path) if self.model_path else None,
            "decoder_sha256": _sha256_file(self.model_path),
            "n_channels": len(ch_names),
            "n_samples": n_samples,
            "n_events": len(self._events),
            "n_predictions": len(self._predictions),
            "dropped_queue_items": self.dropped_items,
            "metadata": self.metadata,
        }
        (self.output_root / "provenance.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
        return self.output_root


def export_full_session_bids(
    output_root: str | Path,
    data_loader,
    predictions: Sequence[dict[str, Any]] = (),
    subject: str = "01",
    session: str = "01",
    task: str = "motorimagery",
    model_path: str | Path | None = None,
    bad_channels: Sequence[str] = (),
) -> Path:
    """One-shot lossless full-recording EEG-BIDS export from an EEGDataLoader."""
    rec = BIDSSessionRecorder(
        output_root=output_root,
        subject=subject,
        session=session,
        task=task,
        sfreq=float(data_loader.sfreq),
        channel_names=list(data_loader.channel_names),
        bad_channels=bad_channels,
        model_path=model_path,
        software_filters={
            "ica_enabled": bool(getattr(data_loader, "ica_enabled", False)),
            "ica_preset": getattr(data_loader, "ica_preset", "none"),
        },
    )
    rec.start()
    if data_loader.raw_data is not None and data_loader.n_samples > 0:
        rec.push_eeg(np.asarray(data_loader.raw_data, dtype=np.float64) * 1e-6)
    for ev in data_loader.events:
        rec.push_event(ev.start_time, max(0.0, ev.end_time - ev.start_time), ev.event_id, ev.label)
    for pr in predictions:
        rec.push_prediction(**pr)
    return rec.stop_and_flush()
