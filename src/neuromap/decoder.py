"""Real-time Motor Imagery BCI Decoder (CSP + LDA) for Neuromap."""

from __future__ import annotations

import math
import time
from pathlib import Path

import joblib
import mne
import numpy as np
from mne.datasets import eegbci
from mne.decoding import CSP
from scipy.signal import butter, sosfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from .config import STANDARD_64_CHANNELS

LABELS: dict[int, str] = {0: "Left Fist", 1: "Right Fist"}
EVENT_ID: dict[str, int] = {"T1": 0, "T2": 1}
_MAX_SOS_CACHE = 16
_FORMAT_VERSION = 1


def compute_wolpaw_itr(
    accuracy: float,
    n_classes: int = 2,
    trial_duration_sec: float = 3.0,
) -> float:
    """Compute Wolpaw Information Transfer Rate (bits/min)."""
    if n_classes <= 1 or trial_duration_sec <= 0.0 or not math.isfinite(accuracy):
        return 0.0
    if accuracy <= 1.0 / n_classes:
        return 0.0
    if accuracy >= 1.0:
        bits_per_trial = math.log2(n_classes)
    else:
        bits_per_trial = (
            math.log2(n_classes)
            + accuracy * math.log2(accuracy)
            + (1.0 - accuracy) * math.log2((1.0 - accuracy) / (n_classes - 1))
        )
    return bits_per_trial * (60.0 / trial_duration_sec)


class MotorImageryDecoder:
    """Causal 8-30 Hz CSP + LDA decoder for Left vs. Right Fist motor imagery."""

    def __init__(
        self,
        l_freq: float = 8.0,
        h_freq: float = 30.0,
        filter_order: int = 4,
        n_components: int = 6,
    ) -> None:
        if not (0.0 < l_freq < h_freq):
            raise ValueError(f"Expected 0 < l_freq < h_freq, got ({l_freq}, {h_freq}).")
        if filter_order < 1:
            raise ValueError(f"Expected filter_order >= 1, got {filter_order}.")
        if n_components < 1:
            raise ValueError(f"Expected n_components >= 1, got {n_components}.")

        self.l_freq = float(l_freq)
        self.h_freq = float(h_freq)
        self.filter_order = int(filter_order)
        self.n_components = int(n_components)
        self.sfreq: float = 160.0
        self.labels: dict[int, str] = dict(LABELS)
        self._sos_cache: dict[float, np.ndarray] = {}
        self.pipeline: Pipeline = self._build_pipeline()
        self.is_fitted: bool = False

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                (
                    "csp",
                    CSP(
                        n_components=self.n_components,
                        reg="ledoit_wolf",
                        log=True,
                        norm_trace=False,
                    ),
                ),
                ("lda", LinearDiscriminantAnalysis()),
            ]
        )

    def _get_sos(self, sfreq: float) -> np.ndarray:
        sfreq_f = float(sfreq)
        if not math.isfinite(sfreq_f) or sfreq_f <= 0.0:
            raise ValueError(f"Invalid sampling rate sfreq={sfreq}.")
        nyq = 0.5 * sfreq_f
        if self.h_freq >= nyq:
            raise ValueError(
                f"Bandpass high cutoff {self.h_freq} Hz must be below Nyquist ({nyq} Hz)."
            )
        if sfreq_f not in self._sos_cache:
            if len(self._sos_cache) >= _MAX_SOS_CACHE:
                self._sos_cache.pop(next(iter(self._sos_cache)))
            self._sos_cache[sfreq_f] = butter(
                self.filter_order,
                [self.l_freq, self.h_freq],
                btype="bandpass",
                fs=sfreq_f,
                output="sos",
            )
        return self._sos_cache[sfreq_f]

    def _causal_bandpass(self, data: np.ndarray, sfreq: float) -> np.ndarray:
        """Strictly causal bandpass with initial-sample offset removal to suppress DC transients."""
        sos = self._get_sos(sfreq)
        centered = data - data[..., :1]
        return np.asarray(sosfilt(sos, centered, axis=-1), dtype=np.float64)

    def train(self, raw: mne.io.BaseRaw) -> dict[str, float | int]:
        """Extract T1/T2 epochs (0.5-3.5s), run stratified CV, and fit final model."""
        sfreq = float(raw.info["sfreq"])
        if not math.isfinite(sfreq) or sfreq <= 0.0:
            raise ValueError(f"Invalid raw sampling rate: {sfreq}.")
        self.sfreq = sfreq

        events, _ = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose=False)
        if len(events) == 0:
            raise ValueError("No T1/T2 motor imagery annotations found in raw recording.")

        epochs = mne.Epochs(
            raw,
            events,
            event_id=EVENT_ID,
            tmin=0.5,
            tmax=3.5,
            picks="eeg",
            baseline=None,
            preload=True,
            verbose=False,
        )

        X = np.asarray(epochs.get_data(copy=False), dtype=np.float64)
        y = np.asarray(epochs.events[:, -1], dtype=np.int64)
        if X.ndim != 3 or X.shape[1] != 64:
            raise ValueError(f"Expected 64 EEG channels in epochs, got shape {X.shape}.")
        if self.n_components > X.shape[1]:
            raise ValueError(
                f"n_components={self.n_components} exceeds channel count {X.shape[1]}."
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("Training epochs contain non-finite (NaN/Inf) samples.")

        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2:
            raise ValueError(f"Need at least 2 classes for MI decoding, got {classes.tolist()}.")
        n_splits = min(5, int(np.min(counts)))
        if n_splits < 2:
            raise ValueError("Need at least 2 epochs per class for cross-validation.")

        # Causal bandpass runs independently per epoch so no cross-fold leakage occurs.
        X_filt = self._causal_bandpass(X, self.sfreq)

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            self._build_pipeline(), X_filt, y, cv=cv, scoring="accuracy"
        )
        mean_acc = float(np.mean(cv_scores))
        itr = compute_wolpaw_itr(mean_acc, n_classes=len(classes), trial_duration_sec=3.0)

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X_filt, y)
        self.is_fitted = True

        return {
            "n_epochs": int(len(y)),
            "n_splits": int(n_splits),
            "cv_accuracy": mean_acc,
            "cv_std": float(np.std(cv_scores)),
            "wolpaw_itr": itr,
        }

    def predict_window(
        self, window_64xT: np.ndarray, sfreq: float | None = None
    ) -> tuple[str, float]:
        """Predict motor imagery class and confidence from a raw-Volt (64, T) window."""
        if not self.is_fitted:
            raise RuntimeError("Decoder must be trained or loaded before inference.")

        arr = np.asarray(window_64xT, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != 64 or arr.shape[1] < 1:
            raise ValueError(
                f"Expected window shape (64, T) with T >= 1, got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input EEG window contains non-finite (NaN/Inf) values.")

        rate = self.sfreq if sfreq is None else float(sfreq)
        filtered = self._causal_bandpass(arr, sfreq=rate)
        probs = np.asarray(
            self.pipeline.predict_proba(filtered[np.newaxis, :, :])[0],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(probs)):
            raise RuntimeError("Decoder produced non-finite class probabilities.")

        pred_idx = int(np.argmax(probs))
        class_id = int(self.pipeline.classes_[pred_idx])
        confidence = float(np.clip(probs[pred_idx], 0.0, 1.0))
        return self.labels.get(class_id, str(class_id)), confidence

    def save(self, path: str | Path) -> Path:
        """Persist decoder state as a module-path-independent joblib dict."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted decoder.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": _FORMAT_VERSION,
            "pipeline": self.pipeline,
            "sfreq": self.sfreq,
            "l_freq": self.l_freq,
            "h_freq": self.h_freq,
            "filter_order": self.filter_order,
            "n_components": self.n_components,
            "labels": dict(self.labels),
        }
        joblib.dump(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> MotorImageryDecoder:
        """Load a pre-trained decoder from disk (supports dict payloads and legacy pickles)."""
        payload = joblib.load(path)
        if isinstance(payload, dict) and "pipeline" in payload:
            decoder = cls(
                l_freq=float(payload["l_freq"]),
                h_freq=float(payload["h_freq"]),
                filter_order=int(payload["filter_order"]),
                n_components=int(payload["n_components"]),
            )
            decoder.sfreq = float(payload["sfreq"])
            decoder.labels = {int(k): str(v) for k, v in payload.get("labels", LABELS).items()}
            decoder.pipeline = payload["pipeline"]
            decoder.is_fitted = True
            return decoder
        if isinstance(payload, cls):
            return payload
        raise TypeError(f"Unsupported decoder artifact type: {type(payload).__name__}.")


def load_eegmmidb_subject(subject: int, runs: list[int] | None = None) -> mne.io.BaseRaw:
    """Download/load and standardize a PhysioNet EEGMMIDB subject in canonical 64-ch order."""
    run_list = runs or [4, 8, 12]
    edf_paths = eegbci.load_data(subject, runs=run_list, update_path=False, verbose=False)
    raws = [mne.io.read_raw_edf(p, preload=True, verbose=False) for p in edf_paths]
    raw = mne.concatenate_raws(raws, verbose=False)
    eegbci.standardize(raw)

    # Reorder to STANDARD_64_CHANNELS so decoder and EEGDataLoader share identical indexing.
    upper_to_actual = {ch.upper(): ch for ch in raw.ch_names}
    ordered = [upper_to_actual[ch.upper()] for ch in STANDARD_64_CHANNELS if ch.upper() in upper_to_actual]
    if len(ordered) == len(STANDARD_64_CHANNELS):
        raw.reorder_channels(ordered)

    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="ignore", verbose=False)
    return raw


def _benchmark_latency_ms(
    decoder: MotorImageryDecoder,
    window_samples: int | None = None,
    n_calls: int = 200,
) -> float:
    """Measure median single-window inference latency (ms) over n_calls."""
    if window_samples is None:
        window_samples = max(1, int(round(2.0 * decoder.sfreq)))
    rng = np.random.default_rng(42)
    dummy_window = rng.standard_normal((64, window_samples), dtype=np.float64) * 1e-5
    # Warm-up call to populate SOS cache
    decoder.predict_window(dummy_window, sfreq=decoder.sfreq)

    latencies_ms: list[float] = []
    for _ in range(n_calls):
        t0 = time.perf_counter()
        decoder.predict_window(dummy_window, sfreq=decoder.sfreq)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(latencies_ms))


def run_cli_benchmark(subjects: range = range(1, 11)) -> None:
    """Benchmark CSP+LDA across PhysioNet EEGMMIDB subjects and print summary."""
    mne.set_log_level("WARNING")
    header = (
        f"{'Subject':>7} | {'Epochs':>6} | {'5-Fold CV Acc (%)':>17} | "
        f"{'Wolpaw ITR (bits/m)':>19} | {'Med Latency (ms)':>16}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)

    accs: list[float] = []
    itrs: list[float] = []
    lats: list[float] = []

    for subj in subjects:
        raw = load_eegmmidb_subject(subj, runs=[4, 8, 12])
        decoder = MotorImageryDecoder()
        metrics = decoder.train(raw)
        med_lat = _benchmark_latency_ms(decoder, n_calls=200)

        acc_pct = float(metrics["cv_accuracy"]) * 100.0
        itr = float(metrics["wolpaw_itr"])
        accs.append(acc_pct)
        itrs.append(itr)
        lats.append(med_lat)

        print(
            f"{subj:>7d} | {int(metrics['n_epochs']):>6d} | "
            f"{acc_pct:>17.2f} | {itr:>19.2f} | {med_lat:>16.3f}"
        )

    print(sep)
    print(
        f"{'Mean':>7} | {'-':>6} | "
        f"{np.mean(accs):>7.2f} +/- {np.std(accs):<6.2f} | "
        f"{np.mean(itrs):>8.2f} +/- {np.std(itrs):<7.2f} | "
        f"{np.mean(lats):>6.3f} +/- {np.std(lats):<6.3f}"
    )


if __name__ == "__main__":
    run_cli_benchmark()