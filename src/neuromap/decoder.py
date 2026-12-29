"""Real-time Motor Imagery BCI Decoder (CSP + LDA) and registry facade for Neuromap."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import mne
import numpy as np
from mne.datasets import eegbci
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from .config import STANDARD_64_CHANNELS
from .decoders import (
    BaseBCIDecoder,
    FBCSPDecoder,
    PredictionResult,
    RiemannianTSDecoder,
    compute_wolpaw_itr,
    create_decoder,
    list_decoders,
    load_decoder,
    register_decoder,
)
from .decoders.base import (
    EVENT_ID_2CLASS as EVENT_ID,
    LABELS_2CLASS as LABELS,
    causal_bandpass_sos,
)


@register_decoder("csp_lda")
class MotorImageryDecoder(BaseBCIDecoder):
    """Causal 8-30 Hz CSP + LDA decoder for motor imagery (backwards-compatible)."""

    decoder_id = "csp_lda"

    def __init__(
        self,
        l_freq: float = 8.0,
        h_freq: float = 30.0,
        filter_order: int = 4,
        n_components: int = 6,
        n_channels: int | None = None,
        abstention_threshold: float = 0.0,
        random_state: int = 42,
    ) -> None:
        if n_components < 1:
            raise ValueError(f"Expected n_components >= 1, got {n_components}.")
        self.n_components = int(n_components)
        super().__init__(
            l_freq=l_freq,
            h_freq=h_freq,
            filter_order=filter_order,
            n_channels=n_channels,
            abstention_threshold=abstention_threshold,
            random_state=random_state,
        )

    def _build_pipeline(self, n_channels: int = 64, sfreq: float = 160.0) -> Pipeline:
        _ = sfreq
        n_comp = min(self.n_components, n_channels)
        return Pipeline(
            [
                (
                    "csp",
                    CSP(
                        n_components=n_comp,
                        reg="ledoit_wolf",
                        log=True,
                        norm_trace=False,
                    ),
                ),
                ("lda", LinearDiscriminantAnalysis()),
            ]
        )

    def _preprocess(self, X: np.ndarray, sfreq: float) -> np.ndarray:
        sos = self._get_sos(sfreq)
        return causal_bandpass_sos(X, sos)

    def _causal_bandpass(self, data: np.ndarray, sfreq: float) -> np.ndarray:
        sos = self._get_sos(sfreq)
        return causal_bandpass_sos(data, sos)

    def get_spatial_patterns(self) -> np.ndarray | None:
        if not self.is_fitted or self.pipeline is None:
            return None
        csp = self.pipeline.named_steps.get("csp")
        if csp is None or not hasattr(csp, "patterns_"):
            return None
        return np.asarray(csp.patterns_, dtype=np.float64)

    def _extra_state(self) -> dict[str, Any]:
        return {"n_components": self.n_components}

    @classmethod
    def _instantiate_from_payload(cls, payload: dict[str, Any]) -> MotorImageryDecoder:
        return cls(
            l_freq=float(payload["l_freq"]),
            h_freq=float(payload["h_freq"]),
            filter_order=int(payload["filter_order"]),
            n_components=int(payload.get("n_components", 6)),
            n_channels=payload.get("n_channels"),
            abstention_threshold=float(payload.get("abstention_threshold", 0.0)),
            random_state=int(payload.get("random_state", 42)),
        )


def _make_1005_montage() -> mne.channels.DigMontage:
    """Use colin27_1005 on MNE >= 1.13 to avoid deprecation warnings, else standard_1005."""
    try:
        return mne.channels.make_standard_montage("colin27_1005")
    except ValueError:
        return mne.channels.make_standard_montage("standard_1005")


def load_eegmmidb_subject(subject: int, runs: list[int] | None = None) -> mne.io.BaseRaw:
    """Download/load and standardize a PhysioNet EEGMMIDB subject in canonical 64-ch order."""
    run_list = runs or [4, 8, 12]
    edf_paths = eegbci.load_data(subject, runs=run_list, update_path=False, verbose=False)
    raws = [mne.io.read_raw_edf(p, preload=True, verbose=False) for p in edf_paths]
    raw = mne.concatenate_raws(raws, verbose=False)
    eegbci.standardize(raw)

    # Reorder to STANDARD_64_CHANNELS so decoder and EEGDataLoader share identical indexing.
    upper_to_actual = {ch.upper(): ch for ch in raw.ch_names}
    ordered = [
        upper_to_actual[ch.upper()]
        for ch in STANDARD_64_CHANNELS
        if ch.upper() in upper_to_actual
    ]
    if len(ordered) == len(STANDARD_64_CHANNELS):
        raw.reorder_channels(ordered)

    raw.set_montage(_make_1005_montage(), on_missing="ignore", verbose=False)
    return raw


def _benchmark_latency_ms(
    decoder: BaseBCIDecoder,
    window_samples: int | None = None,
    n_calls: int = 200,
) -> float:
    """Measure median single-window inference latency (ms) over n_calls."""
    if window_samples is None:
        window_samples = max(1, int(round(2.0 * decoder.sfreq)))
    n_ch = decoder.n_channels or 64
    rng = np.random.default_rng(42)
    dummy_window = rng.standard_normal((n_ch, window_samples), dtype=np.float64) * 1e-5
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


__all__ = [
    "BaseBCIDecoder",
    "EVENT_ID",
    "FBCSPDecoder",
    "LABELS",
    "MotorImageryDecoder",
    "PredictionResult",
    "RiemannianTSDecoder",
    "compute_wolpaw_itr",
    "create_decoder",
    "list_decoders",
    "load_decoder",
    "load_eegmmidb_subject",
    "run_cli_benchmark",
]

if __name__ == "__main__":
    run_cli_benchmark()