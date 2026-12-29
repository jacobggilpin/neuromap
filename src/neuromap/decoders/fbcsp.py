"""Filter Bank Common Spatial Patterns (FBCSP) decoder."""

from __future__ import annotations

from typing import Any

import numpy as np
from mne.decoding import CSP
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

from .base import BaseBCIDecoder, causal_bandpass_sos, register_decoder

DEFAULT_FBCSP_BANDS: tuple[tuple[float, float], ...] = (
    (4.0, 8.0),
    (8.0, 12.0),
    (12.0, 16.0),
    (16.0, 20.0),
    (20.0, 24.0),
    (24.0, 28.0),
    (28.0, 32.0),
    (32.0, 36.0),
    (36.0, 40.0),
)


class _MultiBandCSPTransformer(BaseEstimator, TransformerMixin):
    """Fit independent CSP spatial filters per frequency band inside each CV fold."""

    def __init__(self, n_components: int = 4, reg: str = "ledoit_wolf") -> None:
        self.n_components = n_components
        self.reg = reg

    def fit(self, X: np.ndarray, y: np.ndarray) -> _MultiBandCSPTransformer:
        # X shape: (n_epochs, n_bands, n_channels, n_times)
        n_bands = X.shape[1]
        n_comp = min(self.n_components, X.shape[2])
        self.csps_: list[CSP] = []
        for b in range(n_bands):
            csp = CSP(
                n_components=n_comp,
                reg=self.reg,
                log=True,
                norm_trace=True,
            )
            csp.fit(X[:, b, :, :], y)
            self.csps_.append(csp)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        feats = [csp.transform(X[:, b, :, :]) for b, csp in enumerate(self.csps_)]
        return np.concatenate(feats, axis=1)

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None, **fit_params: Any) -> np.ndarray:
        # Override to ensure each CSP fits strictly on training epochs in Pipeline
        if y is None:
            raise ValueError("y is required to fit _MultiBandCSPTransformer.")
        self.fit(X, y)
        return self.transform(X)


@register_decoder("fbcsp")
class FBCSPDecoder(BaseBCIDecoder):
    """9-band 4-40 Hz Filter Bank CSP + ANOVA feature selection + shrinkage LDA."""

    decoder_id = "fbcsp"

    def __init__(
        self,
        bands: tuple[tuple[float, float], ...] | list[tuple[float, float]] = DEFAULT_FBCSP_BANDS,
        n_components: int = 4,
        k_best: int = 12,
        filter_order: int = 4,
        n_channels: int | None = None,
        abstention_threshold: float = 0.0,
        random_state: int = 42,
    ) -> None:
        self.bands = tuple((float(lo), float(hi)) for lo, hi in bands)
        if not self.bands:
            raise ValueError("bands must be non-empty.")
        self.n_components = int(n_components)
        self.k_best = int(k_best)
        lo_min = min(b[0] for b in self.bands)
        hi_max = max(b[1] for b in self.bands)
        super().__init__(
            l_freq=lo_min,
            h_freq=hi_max,
            filter_order=filter_order,
            n_channels=n_channels,
            abstention_threshold=abstention_threshold,
            random_state=random_state,
        )

    def _active_bands(self, sfreq: float) -> list[tuple[float, float]]:
        nyq = 0.5 * float(sfreq)
        valid = [(lo, hi) for lo, hi in self.bands if 0.0 < lo < hi < nyq]
        if not valid:
            raise ValueError(f"No filterbank bands fit below Nyquist ({nyq} Hz).")
        return valid

    def _preprocess(self, X: np.ndarray, sfreq: float) -> np.ndarray:
        """Apply causal SOS filterbank returning (N, B, C, T)."""
        bands = self._active_bands(sfreq)
        out = np.empty((X.shape[0], len(bands), X.shape[1], X.shape[2]), dtype=np.float64)
        for b_idx, (lo, hi) in enumerate(bands):
            sos = self._get_sos(sfreq, l_freq=lo, h_freq=hi)
            out[:, b_idx, :, :] = causal_bandpass_sos(X, sos)
        return out

    def _build_pipeline(self, n_channels: int, sfreq: float) -> Pipeline:
        n_bands = len(self._active_bands(sfreq))
        n_comp = min(self.n_components, n_channels)
        max_feats = n_bands * n_comp
        k = min(self.k_best, max_feats)
        return Pipeline(
            [
                ("fbcsp", _MultiBandCSPTransformer(n_components=n_comp, reg="ledoit_wolf")),
                ("select", SelectKBest(score_func=f_classif, k=k)),
                ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
            ]
        )

    def get_spatial_patterns(self) -> np.ndarray | None:
        """Return forward patterns from the highest-scoring frequency band CSP."""
        if not self.is_fitted or self.pipeline is None:
            return None
        fbcsp_step: _MultiBandCSPTransformer = self.pipeline.named_steps["fbcsp"]
        selector: SelectKBest = self.pipeline.named_steps["select"]
        scores = np.nan_to_num(selector.scores_, nan=0.0)
        n_comp = min(fbcsp_step.n_components, fbcsp_step.csps_[0].patterns_.shape[1])
        band_scores = [
            float(np.max(scores[b * n_comp : (b + 1) * n_comp]))
            for b in range(len(fbcsp_step.csps_))
        ]
        best_band = int(np.argmax(band_scores))
        return np.asarray(fbcsp_step.csps_[best_band].patterns_[:n_comp], dtype=np.float64)

    def _extra_state(self) -> dict[str, Any]:
        return {
            "bands": [list(b) for b in self.bands],
            "n_components": self.n_components,
            "k_best": self.k_best,
        }

    @classmethod
    def _instantiate_from_payload(cls, payload: dict[str, Any]) -> FBCSPDecoder:
        bands_raw = payload.get("bands", DEFAULT_FBCSP_BANDS)
        return cls(
            bands=tuple((float(b[0]), float(b[1])) for b in bands_raw),
            n_components=int(payload.get("n_components", 4)),
            k_best=int(payload.get("k_best", 12)),
            filter_order=int(payload.get("filter_order", 4)),
            n_channels=payload.get("n_channels"),
            abstention_threshold=float(payload.get("abstention_threshold", 0.0)),
            random_state=int(payload.get("random_state", 42)),
        )
