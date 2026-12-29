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

LABELS: dict[int, str] = {0: "Left Fist", 1: "Right Fist"}
EVENT_ID: dict[str, int] = {"T1": 0, "T2": 1}


def compute_wolpaw_itr(
    accuracy: float,
    n_classes: int = 2,
    trial_duration_sec: float = 3.0,
) -> float:
    """Compute Wolpaw Information Transfer Rate (bits/min)."""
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
        self.l_freq = l_freq
        self.h_freq = h_freq
        self.filter_order = filter_order
        self.n_components = n_components
        self.sfreq: float = 160.0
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
        if sfreq not in self._sos_cache:
            self._sos_cache[sfreq] = butter(
                self.filter_order,
                [self.l_freq, self.h_freq],
                btype="bandpass",
                fs=sfreq,
                output="sos",
            )
        return self._sos_cache[sfreq]

    def _causal_bandpass(self, data: np.ndarray, sfreq: float) -> np.ndarray:
        sos = self._get_sos(sfreq)
        return np.asarray(sosfilt(sos, data, axis=-1), dtype=np.float64)

    def train(self, raw: mne.io.BaseRaw) -> dict[str, float | int]:
        """Extract T1/T2 epochs (0.5-3.5s), run 5-fold CV, and fit final model."""
        self.sfreq = float(raw.info["sfreq"])
        events, _ = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose=False)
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

        X = epochs.get_data(copy=False).astype(np.float64)
        y = epochs.events[:, -1].astype(np.int64)
        X_filt = self._causal_bandpass(X, self.sfreq)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            self._build_pipeline(), X_filt, y, cv=cv, scoring="accuracy"
        )
        mean_acc = float(np.mean(cv_scores))
        itr = compute_wolpaw_itr(mean_acc, n_classes=2, trial_duration_sec=3.0)

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X_filt, y)
        self.is_fitted = True

        return {
            "n_epochs": int(len(y)),
            "cv_accuracy": mean_acc,
            "cv_std": float(np.std(cv_scores)),
            "wolpaw_itr": itr,
        }

    def predict_window(
        self, window_64xT: np.ndarray, sfreq: float = 160.0
    ) -> tuple[str, float]:
        """Predict motor imagery class and confidence from a raw (64, T) window."""
        if not self.is_fitted:
            raise RuntimeError("Decoder must be trained or loaded before inference.")
        if window_64xT.ndim != 2 or window_64xT.shape[0] != 64:
            raise ValueError(
                f"Expected window shape (64, T), got {window_64xT.shape}."
            )

        filtered = self._causal_bandpass(
            np.asarray(window_64xT, dtype=np.float64), sfreq=sfreq
        )
        probs = self.pipeline.predict_proba(filtered[np.newaxis, :, :])[0]
        pred_idx = int(np.argmax(probs))
        return LABELS[pred_idx], float(probs[pred_idx])

    def save(self, path: str | Path) -> Path:
        """Persist the trained decoder to disk via joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted decoder.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> MotorImageryDecoder:
        """Load a pre-trained decoder from disk."""
        decoder = joblib.load(path)
        if not isinstance(decoder, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(decoder).__name__}.")
        return decoder


def load_eegmmidb_subject(subject: int, runs: list[int] | None = None) -> mne.io.BaseRaw:
    """Download/load and standardize a PhysioNet EEGMMIDB subject's MI runs."""
    run_list = runs or [4, 8, 12]
    edf_paths = eegbci.load_data(subject, runs=run_list, verbose=False)
    raws = [mne.io.read_raw_edf(p, preload=True, verbose=False) for p in edf_paths]
    raw = mne.concatenate_raws(raws, verbose=False)
    eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="ignore", verbose=False)
    return raw


def _benchmark_latency_ms(
    decoder: MotorImageryDecoder,
    window_samples: int = 320,
    n_calls: int = 200,
) -> float:
    """Measure median single-window inference latency (ms) over n_calls."""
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
        med_lat = _benchmark_latency_ms(decoder, window_samples=320, n_calls=200)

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