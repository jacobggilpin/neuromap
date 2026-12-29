"""Riemannian Tangent-Space decoder with optional Euclidean Alignment (pure NumPy/SciPy)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import ledoit_wolf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .base import BaseBCIDecoder, causal_bandpass_sos, register_decoder


def _ensure_spd(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Symmetrize and clamp eigenvalues to guarantee strict positive-definiteness."""
    sym = 0.5 * (cov + cov.T)
    vals, vecs = eigh(sym, check_finite=False)
    trace_scale = float(np.mean(np.maximum(vals, 0.0)))
    floor = max(eps * max(trace_scale, 1e-12), 1e-15)
    vals_safe = np.maximum(vals, floor)
    return (vecs * vals_safe) @ vecs.T


def _spd_invsqrt(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    vals, vecs = eigh(sym, check_finite=False)
    trace_scale = float(np.mean(np.maximum(vals, 0.0)))
    floor = max(eps * max(trace_scale, 1e-12), 1e-15)
    inv_sqrt_vals = 1.0 / np.sqrt(np.maximum(vals, floor))
    return (vecs * inv_sqrt_vals) @ vecs.T


def _spd_log(cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    vals, vecs = eigh(sym, check_finite=False)
    trace_scale = float(np.mean(np.maximum(vals, 0.0)))
    floor = max(eps * max(trace_scale, 1e-12), 1e-15)
    log_vals = np.log(np.maximum(vals, floor))
    return (vecs * log_vals) @ vecs.T


def _spd_exp(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    vals, vecs = eigh(sym, check_finite=False)
    exp_vals = np.exp(np.clip(vals, -40.0, 40.0))
    return (vecs * exp_vals) @ vecs.T


def compute_trial_covariances(
    X: np.ndarray,
    shrinkage: float | str = "lw",
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute regularized SPD covariance matrices (N, C, C) for trials (N, C, T)."""
    n_trials, n_ch, n_times = X.shape
    covs = np.empty((n_trials, n_ch, n_ch), dtype=np.float64)
    for i in range(n_trials):
        trial = X[i] - np.mean(X[i], axis=-1, keepdims=True)
        if shrinkage == "lw" and n_times > 2:
            c_mat, _ = ledoit_wolf(trial.T, assume_centered=True)
        else:
            denom = max(n_times - 1, 1)
            c_mat = (trial @ trial.T) / denom
        covs[i] = _ensure_spd(c_mat, eps=eps)
    return covs


def vectorize_symmetric(mat: np.ndarray) -> np.ndarray:
    """Map symmetric (C, C) matrix into Euclidean vector of length C*(C+1)/2 (sqrt(2) off-diag)."""
    n = mat.shape[0]
    iu = np.triu_indices(n)
    vec = mat[iu].copy()
    off_diag = iu[0] != iu[1]
    vec[off_diag] *= np.sqrt(2.0)
    return vec


class EuclideanAligner(BaseEstimator, TransformerMixin):
    """Unsupervised Euclidean Alignment (EA): whitens trials so E[X~ X~^T] ≈ I."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self._online_cov: np.ndarray | None = None
        self._frozen: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> EuclideanAligner:
        covs = compute_trial_covariances(X, shrinkage="lw", eps=self.eps)
        ref = _ensure_spd(np.mean(covs, axis=0), eps=self.eps)
        self.ref_cov_ = ref
        self.ref_invsqrt_ = _spd_invsqrt(ref, eps=self.eps)
        self._online_cov = ref.copy()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        inv_sqrt = getattr(self, "ref_invsqrt_", None)
        if inv_sqrt is None:
            raise RuntimeError("EuclideanAligner must be fitted before transform().")
        return np.einsum("ij,njt->nit", inv_sqrt, X)

    def fit_transform_unlabeled(self, X: np.ndarray) -> np.ndarray:
        """Align an unlabeled target subject/session using only its own covariance."""
        covs = compute_trial_covariances(X, shrinkage="lw", eps=self.eps)
        ref = _ensure_spd(np.mean(covs, axis=0), eps=self.eps)
        inv_sqrt = _spd_invsqrt(ref, eps=self.eps)
        return np.einsum("ij,njt->nit", inv_sqrt, X)

    def update_online(self, window: np.ndarray, alpha: float = 0.05) -> None:
        """Bounded exponential moving average update of reference covariance."""
        if self._frozen or not hasattr(self, "ref_cov_"):
            return
        cov = compute_trial_covariances(window[np.newaxis, :, :], shrinkage="lw", eps=self.eps)[0]
        base = self._online_cov if self._online_cov is not None else self.ref_cov_
        updated = _ensure_spd((1.0 - alpha) * base + alpha * cov, eps=self.eps)
        self._online_cov = updated
        self.ref_invsqrt_ = _spd_invsqrt(updated, eps=self.eps)

    def reset_online(self) -> None:
        if hasattr(self, "ref_cov_"):
            self._online_cov = self.ref_cov_.copy()
            self.ref_invsqrt_ = _spd_invsqrt(self.ref_cov_, eps=self.eps)


class RiemannianTangentSpace(BaseEstimator, TransformerMixin):
    """Log-Euclidean Fréchet mean tangent-space projection for SPD EEG covariances."""

    def __init__(self, eps: float = 1e-6, shrinkage: str = "lw") -> None:
        self.eps = eps
        self.shrinkage = shrinkage

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> RiemannianTangentSpace:
        covs = compute_trial_covariances(X, shrinkage=self.shrinkage, eps=self.eps)
        # Closed-form Log-Euclidean Fréchet mean (fast, exact, strictly SPD, deterministic)
        mean_log = np.mean([_spd_log(c, eps=self.eps) for c in covs], axis=0)
        self.mean_cov_ = _ensure_spd(_spd_exp(mean_log), eps=self.eps)
        self.mean_invsqrt_ = _spd_invsqrt(self.mean_cov_, eps=self.eps)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        covs = compute_trial_covariances(X, shrinkage=self.shrinkage, eps=self.eps)
        n_trials, n_ch, _ = covs.shape
        n_feat = n_ch * (n_ch + 1) // 2
        out = np.empty((n_trials, n_feat), dtype=np.float64)
        ref = self.mean_invsqrt_
        for i in range(n_trials):
            whitened = ref @ covs[i] @ ref
            out[i] = vectorize_symmetric(_spd_log(whitened, eps=self.eps))
        return out


@register_decoder("riemannian_ts")
class RiemannianTSDecoder(BaseBCIDecoder):
    """Riemannian Tangent-Space + optional Euclidean Alignment + Logistic Regression."""

    decoder_id = "riemannian_ts"

    def __init__(
        self,
        l_freq: float = 8.0,
        h_freq: float = 30.0,
        filter_order: int = 4,
        use_ea: bool = True,
        c_reg: float = 1.0,
        n_channels: int | None = None,
        abstention_threshold: float = 0.0,
        random_state: int = 42,
    ) -> None:
        self.use_ea = bool(use_ea)
        self.c_reg = float(c_reg)
        super().__init__(
            l_freq=l_freq,
            h_freq=h_freq,
            filter_order=filter_order,
            n_channels=n_channels,
            abstention_threshold=abstention_threshold,
            random_state=random_state,
        )

    def _preprocess(self, X: np.ndarray, sfreq: float) -> np.ndarray:
        sos = self._get_sos(sfreq)
        return causal_bandpass_sos(X, sos)

    def _build_pipeline(self, n_channels: int, sfreq: float) -> Pipeline:
        _ = (n_channels, sfreq)
        steps: list[tuple[str, Any]] = []
        if self.use_ea:
            steps.append(("ea", EuclideanAligner()))
        try:
            clf = LogisticRegression(
                alpha=1.0 / max(self.c_reg, 1e-6),
                max_iter=500,
                random_state=self.random_state,
            )
        except TypeError:
            clf = LogisticRegression(
                C=self.c_reg,
                max_iter=500,
                random_state=self.random_state,
            )
        steps.extend(
            [
                ("ts", RiemannianTangentSpace(shrinkage="lw")),
                ("scaler", StandardScaler()),
                ("clf", clf),
            ]
        )
        return Pipeline(steps)

    def align_subject_unlabeled(self, X_raw: np.ndarray, sfreq: float | None = None) -> np.ndarray:
        """Apply unsupervised Euclidean Alignment to an unlabeled target subject's epochs."""
        rate = self.sfreq if sfreq is None else float(sfreq)
        X_filt = self._preprocess(np.asarray(X_raw, dtype=np.float64), rate)
        return EuclideanAligner().fit_transform_unlabeled(X_filt)

    def get_spatial_patterns(self) -> np.ndarray | None:
        """Project tangent-space classifier weights back to sensor-level importance (1, C)."""
        if not self.is_fitted or self.pipeline is None or self.n_channels is None:
            return None
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        weights = np.mean(np.abs(clf.coef_), axis=0)
        n_ch = self.n_channels
        mat = np.zeros((n_ch, n_ch), dtype=np.float64)
        iu = np.triu_indices(n_ch)
        mat[iu] = weights
        mat = 0.5 * (mat + mat.T)
        sensor_importance = np.sum(mat, axis=1, keepdims=True).T
        norm = float(np.max(sensor_importance))
        if norm > 0.0:
            sensor_importance /= norm
        return sensor_importance

    def _extra_state(self) -> dict[str, Any]:
        return {
            "use_ea": self.use_ea,
            "c_reg": self.c_reg,
        }

    @classmethod
    def _instantiate_from_payload(cls, payload: dict[str, Any]) -> RiemannianTSDecoder:
        return cls(
            l_freq=float(payload.get("l_freq", 8.0)),
            h_freq=float(payload.get("h_freq", 30.0)),
            filter_order=int(payload.get("filter_order", 4)),
            use_ea=bool(payload.get("use_ea", True)),
            c_reg=float(payload.get("c_reg", 1.0)),
            n_channels=payload.get("n_channels"),
            abstention_threshold=float(payload.get("abstention_threshold", 0.0)),
            random_state=int(payload.get("random_state", 42)),
        )
