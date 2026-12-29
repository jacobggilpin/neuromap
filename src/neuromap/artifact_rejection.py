"""Causal Artifact Subspace Reconstruction (ASR) and unified spatial artifact pipeline."""

from __future__ import annotations

import threading
from typing import Sequence

import numpy as np
from scipy.linalg import eigh

from .signal_quality import SignalQualityEstimator, interpolate_bad_channels


class CausalASR:
    """Lightweight streaming Artifact Subspace Reconstruction (Mullen et al. 2015)."""

    def __init__(self, cutoff_k: float = 15.0, eps: float = 1e-6) -> None:
        if cutoff_k <= 0.0:
            raise ValueError(f"cutoff_k must be > 0, got {cutoff_k}.")
        self.cutoff_k = float(cutoff_k)
        self.eps = float(eps)
        self.is_fitted: bool = False
        self._mixing: np.ndarray | None = None
        self._inv_sqrt: np.ndarray | None = None
        self._thresholds: np.ndarray | None = None

    def fit(self, clean_data: np.ndarray, subwindow_samples: int = 80) -> CausalASR:
        """Calibrate baseline subspace covariance and per-mode RMS thresholds from clean EEG."""
        X = np.asarray(clean_data, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] < 8:
            raise ValueError(f"Expected clean_data shape (C, T) with T >= 8, got {X.shape}.")
        Xc = X - np.mean(X, axis=1, keepdims=True)
        n_ch, n_t = Xc.shape

        cov = (Xc @ Xc.T) / max(n_t - 1, 1)
        cov = 0.5 * (cov + cov.T)
        vals, vecs = eigh(cov, check_finite=False)
        trace_scale = float(np.mean(np.maximum(vals, 0.0)))
        floor = max(self.eps * max(trace_scale, 1e-12), 1e-18)
        vals_safe = np.maximum(vals, floor)

        self._mixing = (vecs * np.sqrt(vals_safe)) @ vecs.T
        self._inv_sqrt = (vecs * (1.0 / np.sqrt(vals_safe))) @ vecs.T

        # Estimate robust RMS distribution along each baseline eigen-direction
        proj = vecs.T @ Xc
        win_len = max(4, min(subwindow_samples, n_t // 2))
        stride = max(1, win_len // 2)
        rms_list = []
        for start in range(0, n_t - win_len + 1, stride):
            seg = proj[:, start : start + win_len]
            rms_list.append(np.sqrt(np.mean(seg ** 2, axis=1)))
        if rms_list:
            rms_mat = np.stack(rms_list, axis=0)
            med = np.median(rms_mat, axis=0)
            mad = np.median(np.abs(rms_mat - med), axis=0) * 1.4826
            self._thresholds = (med + self.cutoff_k * np.maximum(mad, med * 0.1 + 1e-12)) ** 2
        else:
            self._thresholds = vals_safe * (self.cutoff_k ** 2)

        self._eigvecs = vecs
        self.is_fitted = True
        return self

    def apply(self, window: np.ndarray) -> tuple[np.ndarray, float]:
        """Reconstruct artifactual eigen-subspaces; returns (cleaned_window, artifact_fraction)."""
        arr = np.asarray(window, dtype=np.float64)
        if not self.is_fitted or self._mixing is None or self._inv_sqrt is None or self._thresholds is None:
            return arr.copy(), 0.0

        mean = np.mean(arr, axis=1, keepdims=True)
        Xc = arr - mean
        n_t = Xc.shape[1]
        cov = (Xc @ Xc.T) / max(n_t - 1, 1)
        cov = 0.5 * (cov + cov.T)

        vals, vecs = eigh(cov, check_finite=False)
        # Project baseline thresholds onto incoming eigenvectors
        proj_basis = self._eigvecs.T @ vecs
        thresh = np.sum((proj_basis ** 2) * self._thresholds[:, np.newaxis], axis=0)

        keep = vals <= thresh
        if np.all(keep):
            return arr.copy(), 0.0

        # Smooth subspace reconstruction: replace only high-variance artifact modes
        reject_frac = float(np.sum(~keep) / len(keep))
        v_proj = vecs.T @ self._mixing
        # For clean modes keep identity; for artifact modes map back through baseline subspace
        keep_mat = vecs[:, keep]
        recon_op = keep_mat @ keep_mat.T
        if np.any(~keep):
            bad_vecs = vecs[:, ~keep]
            # Scale rejected directions down to their threshold variance instead of hard zeroing
            scale = np.sqrt(np.maximum(thresh[~keep], 1e-18) / np.maximum(vals[~keep], 1e-18))
            scale = np.clip(scale, 0.0, 1.0)
            recon_op = recon_op + (bad_vecs * scale) @ bad_vecs.T

        _ = v_proj
        cleaned = recon_op @ Xc + mean
        return cleaned, reject_frac


class SpatialArtifactPipeline:
    """Thread-safe closed-loop artifact pipeline: bad-ch repair -> Causal ASR -> FastICA proj."""

    def __init__(
        self,
        sfreq: float = 160.0,
        enable_asr: bool = False,
        enable_bad_ch_repair: bool = True,
        enable_ica_proj: bool = False,
        apply_to_decoder: bool = True,
        cutoff_k: float = 15.0,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.sfreq = float(sfreq)
        self.enable_asr = bool(enable_asr)
        self.enable_bad_ch_repair = bool(enable_bad_ch_repair)
        self.enable_ica_proj = bool(enable_ica_proj)
        self.apply_to_decoder = bool(apply_to_decoder)
        self.channel_names = list(channel_names) if channel_names is not None else None
        self.asr = CausalASR(cutoff_k=cutoff_k)
        self.sqi_estimator = SignalQualityEstimator(sfreq=sfreq)
        self._ica_proj: np.ndarray | None = None
        self.last_artifact_fraction: float = 0.0

    def set_ica_projection(self, proj_matrix: np.ndarray | None, enabled: bool) -> None:
        with self._lock:
            self._ica_proj = None if proj_matrix is None else np.asarray(proj_matrix, dtype=np.float64).copy()
            self.enable_ica_proj = bool(enabled)

    def calibrate_asr(self, clean_data: np.ndarray) -> None:
        with self._lock:
            self.asr.fit(clean_data)

    def process(
        self,
        window: np.ndarray,
        input_unit: str = "V",
        bad_indices: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Process a (C, T) window returning cleaned data in the same input_unit."""
        with self._lock:
            if not self.apply_to_decoder:
                return window
            out = np.asarray(window, dtype=np.float64).copy()
            scale_to_uv = 1e6 if input_unit == "V" else 1.0

            if self.enable_bad_ch_repair:
                if bad_indices is None:
                    report = self.sqi_estimator.evaluate(out * scale_to_uv, channel_names=self.channel_names, sfreq=self.sfreq)
                    idx_map = {ch.name: i for i, ch in enumerate(report.channels)}
                    b_idx = [idx_map[name] for name in report.bad_channels if name in idx_map]
                else:
                    b_idx = list(bad_indices)
                if b_idx:
                    out = interpolate_bad_channels(out, b_idx, channel_names=self.channel_names)

            if self.enable_asr and self.asr.is_fitted:
                out, frac = self.asr.apply(out)
                self.last_artifact_fraction = frac
            else:
                self.last_artifact_fraction = 0.0

            if self.enable_ica_proj and self._ica_proj is not None and self._ica_proj.shape == (out.shape[0], out.shape[0]):
                out = self._ica_proj @ out

            return out
