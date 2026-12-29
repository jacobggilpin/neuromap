"""Abstract BCI decoder contract, registry, epoching, and calibration metrics."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib
import mne
import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

LABELS_2CLASS: dict[int, str] = {0: "Left Fist", 1: "Right Fist"}
LABELS_3CLASS: dict[int, str] = {0: "Left Fist", 1: "Right Fist", 2: "Rest"}
EVENT_ID_2CLASS: dict[str, int] = {"T1": 0, "T2": 1}
EVENT_ID_3CLASS: dict[str, int] = {"T1": 0, "T2": 1, "T0": 2}
FORMAT_VERSION = 2

_MAX_SOS_CACHE = 32
_DECODER_REGISTRY: dict[str, type[BaseBCIDecoder]] = {}


def register_decoder(decoder_id: str) -> Callable[[type[BaseBCIDecoder]], type[BaseBCIDecoder]]:
    """Register a concrete BaseBCIDecoder subclass under a unique string ID."""
    key = decoder_id.strip().lower()

    def decorator(cls: type[BaseBCIDecoder]) -> type[BaseBCIDecoder]:
        cls.decoder_id = key
        _DECODER_REGISTRY[key] = cls
        return cls

    return decorator


def list_decoders() -> list[str]:
    """Return sorted registered decoder IDs."""
    return sorted(_DECODER_REGISTRY.keys())


def create_decoder(decoder_id: str, **kwargs: Any) -> BaseBCIDecoder:
    """Instantiate a registered decoder by ID."""
    key = decoder_id.strip().lower()
    if key not in _DECODER_REGISTRY:
        raise ValueError(
            f"Unknown decoder {decoder_id!r}. Available: {list_decoders()}."
        )
    return _DECODER_REGISTRY[key](**kwargs)


def load_decoder(path: str | Path) -> BaseBCIDecoder:
    """Load any saved Neuromap BCI decoder artifact (v1 legacy or v2 registry)."""
    payload = joblib.load(path)
    if isinstance(payload, dict) and "pipeline" in payload:
        decoder_id = str(payload.get("decoder_id", "csp_lda")).strip().lower()
        if decoder_id not in _DECODER_REGISTRY:
            raise ValueError(
                f"Artifact requires unregistered decoder {decoder_id!r}. "
                f"Available: {list_decoders()}."
            )
        cls = _DECODER_REGISTRY[decoder_id]
        return cls._from_payload(payload)
    if isinstance(payload, BaseBCIDecoder):
        return payload
    raise TypeError(f"Unsupported decoder artifact type: {type(payload).__name__}.")


@dataclass
class PredictionResult:
    """Structured prediction emitted by any BaseBCIDecoder."""

    label: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    abstained: bool = False
    latency_ms: float = 0.0
    stream_epoch: int = 0
    decoder_id: str = ""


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


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: np.ndarray | None = None,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute balanced accuracy, Cohen's kappa, macro ROC-AUC, Brier score, and ECE."""
    y_t = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    if probs.ndim != 2 or len(y_t) != probs.shape[0] or len(y_t) == 0:
        raise ValueError("Incompatible shapes for y_true and y_prob.")

    cls_arr = np.arange(probs.shape[1]) if classes is None else np.asarray(classes, dtype=np.int64)
    cls_to_idx = {int(c): i for i, c in enumerate(cls_arr)}
    y_idx = np.array([cls_to_idx[int(v)] for v in y_t], dtype=np.int64)
    y_pred_idx = np.argmax(probs, axis=1)

    bal_acc = float(balanced_accuracy_score(y_idx, y_pred_idx))
    kappa = float(cohen_kappa_score(y_idx, y_pred_idx)) if len(np.unique(y_idx)) > 1 else 0.0

    # One-hot targets for Brier score
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_idx)), y_idx] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # Macro ROC-AUC
    try:
        if probs.shape[1] == 2:
            auc = float(roc_auc_score(y_idx, probs[:, 1]))
        else:
            auc = float(roc_auc_score(y_idx, probs, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")

    # Expected Calibration Error (ECE)
    conf = np.max(probs, axis=1)
    correct = (y_pred_idx == y_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    ece = 0.0
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == len(edges) - 2 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(conf)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))

    return {
        "balanced_accuracy": bal_acc,
        "cohen_kappa": kappa,
        "macro_roc_auc": auc,
        "brier_score": brier,
        "ece": float(ece),
    }


def compute_rest_fpr_per_min(
    rest_probs: np.ndarray,
    rest_labels: np.ndarray,
    hop_sec: float = 0.1,
    abstention_threshold: float = 0.6,
) -> float:
    """Compute false-positive motor-imagery activations per minute on Rest (T0) windows."""
    if rest_probs.size == 0 or hop_sec <= 0.0:
        return 0.0
    max_p = np.max(rest_probs, axis=1)
    pred = np.argmax(rest_probs, axis=1)
    # False positive: emitted Left (0) or Right (1) with confidence >= threshold
    is_mi_fp = (pred != 2) & (max_p >= abstention_threshold)
    duration_min = (len(rest_labels) * hop_sec) / 60.0
    if duration_min <= 0.0:
        return 0.0
    return float(np.sum(is_mi_fp) / duration_min)


def causal_bandpass_sos(data: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Strictly causal SOS bandpass with initial-sample offset removal to suppress DC transients."""
    centered = data - data[..., :1]
    return np.asarray(sosfilt(sos, centered, axis=-1), dtype=np.float64)


def extract_mi_epochs(
    raw: mne.io.BaseRaw,
    tmin: float = 0.5,
    tmax: float = 3.5,
    include_rest: bool = False,
    window_sec: float | None = None,
    rest_stride_sec: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, str]]:
    """Extract EEG motor imagery epochs and run-group indices from an MNE Raw recording."""
    event_id = EVENT_ID_3CLASS if include_rest else EVENT_ID_2CLASS
    labels_map = dict(LABELS_3CLASS if include_rest else LABELS_2CLASS)

    events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose=False)
    if len(events) == 0:
        raise ValueError("No motor imagery annotations (T1/T2) found in raw recording.")

    eff_tmax = (tmin + float(window_sec)) if window_sec is not None else float(tmax)
    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=float(tmin),
        tmax=eff_tmax,
        picks="eeg",
        baseline=None,
        preload=True,
        verbose=False,
    )
    X = np.asarray(epochs.get_data(copy=False), dtype=np.float64)
    y = np.asarray(epochs.events[:, -1], dtype=np.int64)

    # Approximate run groups from large sample gaps or evenly partitioned annotations
    ev_samples = np.asarray(epochs.events[:, 0], dtype=np.int64)
    if len(ev_samples) > 1:
        diffs = np.diff(ev_samples)
        median_gap = float(np.median(diffs))
        run_breaks = diffs > max(median_gap * 1.8, float(raw.info["sfreq"]) * 12.0)
        groups = np.concatenate(([0], np.cumsum(run_breaks))).astype(np.int64)
    else:
        groups = np.zeros(len(y), dtype=np.int64)

    if len(np.unique(groups)) < 2 and len(y) >= 15:
        # Fall back to 3 contiguous chronological blocks (approximating runs 4, 8, 12)
        groups = (np.arange(len(y)) * 3 // len(y)).astype(np.int64)

    # Trim trailing unused sample so shape matches int(round(window_sec * sfreq)) cleanly
    if window_sec is not None:
        target_len = max(1, int(round(float(window_sec) * float(raw.info["sfreq"]))))
        if X.shape[-1] > target_len:
            X = X[..., :target_len]

    _ = rest_stride_sec  # reserved for multi-crop Rest extraction
    return X, y, groups, labels_map


class BaseBCIDecoder(ABC):
    """Unified interface for all real-time motor imagery BCI decoders."""

    decoder_id: str = "base"

    def __init__(
        self,
        l_freq: float = 8.0,
        h_freq: float = 30.0,
        filter_order: int = 4,
        n_channels: int | None = None,
        abstention_threshold: float = 0.0,
        random_state: int = 42,
    ) -> None:
        if not (0.0 < l_freq < h_freq):
            raise ValueError(f"Expected 0 < l_freq < h_freq, got ({l_freq}, {h_freq}).")
        if filter_order < 1:
            raise ValueError(f"Expected filter_order >= 1, got {filter_order}.")
        if not (0.0 <= abstention_threshold <= 1.0):
            raise ValueError(f"abstention_threshold must be in [0, 1], got {abstention_threshold}.")

        self.l_freq = float(l_freq)
        self.h_freq = float(h_freq)
        self.filter_order = int(filter_order)
        self.n_channels: int | None = int(n_channels) if n_channels is not None else None
        self.channel_names: list[str] = []
        self.sfreq: float = 160.0
        self.window_sec: float = 2.0
        self.labels: dict[int, str] = dict(LABELS_2CLASS)
        self.abstention_threshold: float = float(abstention_threshold)
        self.random_state: int = int(random_state)
        self.pipeline: Any = None
        self.is_fitted: bool = False
        self.metadata: dict[str, Any] = {}
        self._sos_cache: dict[tuple[float, float, float], np.ndarray] = {}

    def _get_sos(
        self,
        sfreq: float,
        l_freq: float | None = None,
        h_freq: float | None = None,
    ) -> np.ndarray:
        sfreq_f = float(sfreq)
        lo = self.l_freq if l_freq is None else float(l_freq)
        hi = self.h_freq if h_freq is None else float(h_freq)
        if not math.isfinite(sfreq_f) or sfreq_f <= 0.0:
            raise ValueError(f"Invalid sampling rate sfreq={sfreq}.")
        nyq = 0.5 * sfreq_f
        if hi >= nyq:
            raise ValueError(
                f"Bandpass high cutoff {hi} Hz must be below Nyquist ({nyq} Hz)."
            )
        key = (sfreq_f, lo, hi)
        if key not in self._sos_cache:
            if len(self._sos_cache) >= _MAX_SOS_CACHE:
                self._sos_cache.pop(next(iter(self._sos_cache)))
            self._sos_cache[key] = butter(
                self.filter_order,
                [lo, hi],
                btype="bandpass",
                fs=sfreq_f,
                output="sos",
            )
        return self._sos_cache[key]

    @abstractmethod
    def _build_pipeline(self, n_channels: int, sfreq: float) -> Any:
        """Construct a fresh, unfitted scikit-learn Pipeline."""

    @abstractmethod
    def _preprocess(self, X: np.ndarray, sfreq: float) -> np.ndarray:
        """Transform raw-Volt (..., C, T) array into decoder input representation."""

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sfreq: float = 160.0,
        channel_names: list[str] | None = None,
        labels: dict[int, str] | None = None,
        groups: np.ndarray | None = None,
        cv_protocol: str = "kfold",
    ) -> dict[str, Any]:
        """Cross-validate strictly inside each fold and fit final model on (X, y)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 3 or X_arr.shape[0] != len(y_arr) or X_arr.shape[2] < 1:
            raise ValueError(f"Expected X shape (N, C, T) matching y ({len(y_arr)}), got {X_arr.shape}.")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("Training data contains non-finite (NaN/Inf) samples.")

        sfreq_f = float(sfreq)
        if not math.isfinite(sfreq_f) or sfreq_f <= 0.0:
            raise ValueError(f"Invalid sampling rate: {sfreq}.")

        self.sfreq = sfreq_f
        self.n_channels = int(X_arr.shape[1])
        self.window_sec = float(X_arr.shape[2]) / sfreq_f
        if channel_names is not None:
            self.channel_names = list(channel_names)
        if labels is not None:
            self.labels = {int(k): str(v) for k, v in labels.items()}
        else:
            unique_y = sorted(int(c) for c in np.unique(y_arr))
            self.labels = {c: LABELS_3CLASS.get(c, str(c)) for c in unique_y}

        classes, counts = np.unique(y_arr, return_counts=True)
        if len(classes) < 2:
            raise ValueError(f"Need at least 2 classes for decoding, got {classes.tolist()}.")

        X_proc = self._preprocess(X_arr, sfreq_f)

        # Select leak-free CV splitter
        if cv_protocol == "runwise" and groups is not None and len(np.unique(groups)) >= 2:
            splitter = LeaveOneGroupOut()
            splits = list(splitter.split(X_proc, y_arr, groups=groups))
        else:
            n_splits = min(5, int(np.min(counts)))
            if n_splits < 2:
                raise ValueError("Need at least 2 epochs per class for cross-validation.")
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            splits = list(splitter.split(X_proc, y_arr))

        cv_scores: list[float] = []
        oof_probs = np.zeros((len(y_arr), len(classes)), dtype=np.float64)
        for train_idx, val_idx in splits:
            if len(np.unique(y_arr[train_idx])) < len(classes):
                continue
            fold_pipe = self._build_pipeline(self.n_channels, sfreq_f)
            fold_pipe.fit(X_proc[train_idx], y_arr[train_idx])
            val_prob = np.asarray(fold_pipe.predict_proba(X_proc[val_idx]), dtype=np.float64)
            oof_probs[val_idx] = val_prob
            pred_cls = fold_pipe.classes_[np.argmax(val_prob, axis=1)]
            cv_scores.append(float(np.mean(pred_cls == y_arr[val_idx])))

        mean_acc = float(np.mean(cv_scores)) if cv_scores else float("nan")
        std_acc = float(np.std(cv_scores)) if cv_scores else float("nan")
        itr = compute_wolpaw_itr(mean_acc, n_classes=len(classes), trial_duration_sec=max(self.window_sec, 0.1))

        cal = {}
        try:
            cal = compute_calibration_metrics(y_arr, oof_probs, classes=classes)
        except Exception:
            pass

        # Fit final model on full dataset
        self.pipeline = self._build_pipeline(self.n_channels, sfreq_f)
        self.pipeline.fit(X_proc, y_arr)
        self.is_fitted = True

        metrics: dict[str, Any] = {
            "decoder_id": self.decoder_id,
            "n_epochs": int(len(y_arr)),
            "n_channels": int(self.n_channels),
            "n_classes": int(len(classes)),
            "n_splits": int(len(cv_scores)),
            "cv_protocol": cv_protocol,
            "window_sec": float(self.window_sec),
            "cv_accuracy": mean_acc,
            "cv_std": std_acc,
            "wolpaw_itr": itr,
            **cal,
        }
        self.metadata = dict(metrics)
        return metrics

    def train(
        self,
        raw: mne.io.BaseRaw,
        include_rest: bool = False,
        window_sec: float | None = None,
        cv_protocol: str = "kfold",
        groups: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Extract epochs from an MNE Raw recording, cross-validate, and fit final model."""
        X, y, auto_groups, labels = extract_mi_epochs(
            raw,
            tmin=0.5,
            tmax=3.5,
            include_rest=include_rest,
            window_sec=window_sec,
        )
        eff_groups = auto_groups if groups is None else np.asarray(groups, dtype=np.int64)
        ch_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
        return self.fit(
            X,
            y,
            sfreq=float(raw.info["sfreq"]),
            channel_names=ch_names,
            labels=labels,
            groups=eff_groups,
            cv_protocol=cv_protocol,
        )

    def predict_proba_window(
        self,
        window_cxT: np.ndarray,
        sfreq: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (classes, probabilities) for a raw-Volt (C, T) window."""
        if not self.is_fitted or self.pipeline is None:
            raise RuntimeError("Decoder must be trained or loaded before inference.")

        arr = np.asarray(window_cxT, dtype=np.float64)
        expected_c = self.n_channels if self.n_channels is not None else 64
        if arr.ndim != 2 or arr.shape[0] != expected_c or arr.shape[1] < 1:
            raise ValueError(
                f"Expected window shape ({expected_c}, T) with T >= 1, got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input EEG window contains non-finite (NaN/Inf) values.")

        rate = self.sfreq if sfreq is None else float(sfreq)
        proc = self._preprocess(arr[np.newaxis, :, :], rate)
        probs = np.asarray(self.pipeline.predict_proba(proc)[0], dtype=np.float64)
        if not np.all(np.isfinite(probs)):
            raise RuntimeError("Decoder produced non-finite class probabilities.")
        probs = np.clip(probs, 0.0, 1.0)
        p_sum = float(np.sum(probs))
        if p_sum > 0.0:
            probs /= p_sum
        return np.asarray(self.pipeline.classes_, dtype=np.int64), probs

    def predict_result(
        self,
        window_cxT: np.ndarray,
        sfreq: float | None = None,
        stream_epoch: int = 0,
    ) -> PredictionResult:
        """Predict structured PredictionResult with probabilities, abstention, and latency."""
        t0 = time.perf_counter()
        classes, probs = self.predict_proba_window(window_cxT, sfreq=sfreq)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        prob_dict = {
            self.labels.get(int(c), str(int(c))): float(p)
            for c, p in zip(classes, probs)
        }
        pred_idx = int(np.argmax(probs))
        class_id = int(classes[pred_idx])
        confidence = float(probs[pred_idx])
        label = self.labels.get(class_id, str(class_id))

        abstained = False
        if self.abstention_threshold > 0.0 and confidence < self.abstention_threshold:
            label = "Rest"
            abstained = True

        return PredictionResult(
            label=label,
            confidence=confidence,
            probabilities=prob_dict,
            abstained=abstained,
            latency_ms=latency_ms,
            stream_epoch=int(stream_epoch),
            decoder_id=self.decoder_id,
        )

    def predict_window(
        self,
        window_64xT: np.ndarray,
        sfreq: float | None = None,
    ) -> tuple[str, float]:
        """Backwards-compatible prediction returning (label, confidence)."""
        res = self.predict_result(window_64xT, sfreq=sfreq)
        return res.label, res.confidence

    def get_spatial_patterns(self) -> np.ndarray | None:
        """Return interpretable sensor-space forward patterns (K, C) if available."""
        return None

    def _extra_state(self) -> dict[str, Any]:
        return {}

    def _restore_extra_state(self, payload: dict[str, Any]) -> None:
        pass

    def save(self, path: str | Path) -> Path:
        """Persist decoder state as a module-path-independent joblib dict (v2)."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted decoder.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "decoder_id": self.decoder_id,
            "pipeline": self.pipeline,
            "sfreq": self.sfreq,
            "l_freq": self.l_freq,
            "h_freq": self.h_freq,
            "filter_order": self.filter_order,
            "n_channels": self.n_channels,
            "channel_names": list(self.channel_names),
            "window_sec": self.window_sec,
            "abstention_threshold": self.abstention_threshold,
            "random_state": self.random_state,
            "labels": dict(self.labels),
            "metadata": dict(self.metadata),
        }
        payload.update(self._extra_state())
        joblib.dump(payload, out_path)
        return out_path

    @classmethod
    def _from_payload(cls, payload: dict[str, Any]) -> BaseBCIDecoder:
        decoder = cls._instantiate_from_payload(payload)
        decoder.sfreq = float(payload["sfreq"])
        decoder.n_channels = int(payload.get("n_channels") or 64)
        decoder.channel_names = list(payload.get("channel_names", []))
        decoder.window_sec = float(payload.get("window_sec", 2.0))
        decoder.abstention_threshold = float(payload.get("abstention_threshold", 0.0))
        decoder.labels = {int(k): str(v) for k, v in payload.get("labels", LABELS_2CLASS).items()}
        decoder.metadata = dict(payload.get("metadata", {}))
        decoder.pipeline = payload["pipeline"]
        decoder._restore_extra_state(payload)
        decoder.is_fitted = True
        return decoder

    @classmethod
    def _instantiate_from_payload(cls, payload: dict[str, Any]) -> BaseBCIDecoder:
        return cls(
            l_freq=float(payload["l_freq"]),
            h_freq=float(payload["h_freq"]),
            filter_order=int(payload["filter_order"]),
            n_channels=payload.get("n_channels"),
            abstention_threshold=float(payload.get("abstention_threshold", 0.0)),
            random_state=int(payload.get("random_state", 42)),
        )

    @classmethod
    def load(cls, path: str | Path) -> BaseBCIDecoder:
        """Load a pre-trained decoder from disk (supports v1 legacy and v2 artifacts)."""
        payload = joblib.load(path)
        if isinstance(payload, dict) and "pipeline" in payload:
            decoder_id = str(payload.get("decoder_id", "csp_lda")).strip().lower()
            if cls is BaseBCIDecoder or cls.decoder_id == "base":
                return load_decoder(path)
            if decoder_id != cls.decoder_id:
                raise TypeError(
                    f"Expected decoder {cls.decoder_id!r}, got {decoder_id!r}."
                )
            return cls._from_payload(payload)
        if isinstance(payload, cls):
            return payload
        raise TypeError(f"Expected {cls.__name__}, got {type(payload).__name__}.")
