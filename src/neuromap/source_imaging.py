"""VTK-free cortical source imaging (sLORETA), μ/β ERD/ERS tracking, and Haufe CSP patterns."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import STANDARD_64_CHANNELS

LEFT_MOTOR_ROI = ("C3", "FC3", "CP3", "C1")
RIGHT_MOTOR_ROI = ("C4", "FC4", "CP4", "C2")


def compute_haufe_patterns(
    X: np.ndarray,
    filters: np.ndarray,
    sources: np.ndarray | None = None,
    reg: float = 1e-6,
) -> np.ndarray:
    """Transform backward spatial filters W (K, C) into forward activation patterns A (K, C).

    Implements Haufe et al. (2014): A = Sigma_X W^T Sigma_S^{-1}.
    Accepts X as (C, T) or (N, C, T).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    W = np.asarray(filters, dtype=np.float64)
    if W.ndim != 2:
        raise ValueError(f"Expected filters shape (K, C), got {W.shape}.")
    if X_arr.ndim == 3:
        # Concatenate trials along time axis: (C, N*T)
        X_2d = np.transpose(X_arr, (1, 0, 2)).reshape(X_arr.shape[1], -1)
    elif X_arr.ndim == 2:
        X_2d = X_arr
    else:
        raise ValueError(f"Expected X shape (C, T) or (N, C, T), got {X_arr.shape}.")

    if X_2d.shape[0] != W.shape[1]:
        raise ValueError(f"Channel mismatch: X has {X_2d.shape[0]}, filters have {W.shape[1]}.")

    Xc = X_2d - np.mean(X_2d, axis=1, keepdims=True)
    denom = max(Xc.shape[1] - 1, 1)
    cov_x = (Xc @ Xc.T) / denom

    S = (W @ Xc) if sources is None else np.asarray(sources, dtype=np.float64)
    Sc = S - np.mean(S, axis=1, keepdims=True)
    cov_s = (Sc @ Sc.T) / max(Sc.shape[1] - 1, 1)
    cov_s_reg = cov_s + np.eye(cov_s.shape[0]) * max(reg * float(np.trace(cov_s) / max(cov_s.shape[0], 1)), 1e-18)

    # A^T = Sigma_X @ W^T @ Sigma_S^{-1} -> A = (Sigma_S^{-1} @ W @ Sigma_X)
    A_t = cov_x @ W.T @ np.linalg.inv(cov_s_reg)
    return A_t.T


class BandPowerTracker:
    """Computes live μ (8-12 Hz) / β (13-30 Hz) ERD/ERS (%) and sensorimotor laterality index."""

    def __init__(
        self,
        sfreq: float = 160.0,
        mu_band: tuple[float, float] = (8.0, 12.0),
        beta_band: tuple[float, float] = (13.0, 30.0),
    ) -> None:
        self.sfreq = float(sfreq)
        self.mu_band = (float(mu_band[0]), float(mu_band[1]))
        self.beta_band = (float(beta_band[0]), float(beta_band[1]))
        self.baseline_mu: np.ndarray | None = None
        self.baseline_beta: np.ndarray | None = None

    def _band_power(self, window: np.ndarray, band: tuple[float, float]) -> np.ndarray:
        arr = np.asarray(window, dtype=np.float64)
        n_t = arr.shape[-1]
        win = np.hanning(n_t)
        centered = arr - np.mean(arr, axis=-1, keepdims=True)
        spec = np.abs(np.fft.rfft(centered * win, axis=-1)) ** 2
        freqs = np.fft.rfftfreq(n_t, d=1.0 / self.sfreq)
        mask = (freqs >= band[0]) & (freqs <= band[1])
        if not np.any(mask):
            return np.zeros(arr.shape[0], dtype=np.float64)
        return np.mean(spec[:, mask], axis=-1)

    def fit_baseline(self, rest_window: np.ndarray) -> None:
        self.baseline_mu = np.maximum(self._band_power(rest_window, self.mu_band), 1e-24)
        self.baseline_beta = np.maximum(self._band_power(rest_window, self.beta_band), 1e-24)

    def compute_erd_ers(
        self,
        window: np.ndarray,
        band: str = "mu",
        channel_names: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return (erd_ers_pct (C,), laterality_index). Negative = ERD, positive = ERS."""
        if band == "beta":
            pow_cur = self._band_power(window, self.beta_band)
            base = self.baseline_beta
        else:
            pow_cur = self._band_power(window, self.mu_band)
            base = self.baseline_mu

        if base is None or len(base) != len(pow_cur):
            # Auto-reference against median channel power if no rest baseline set
            ref = np.maximum(float(np.median(pow_cur)), 1e-24)
            erd_pct = ((pow_cur - ref) / ref) * 100.0
        else:
            erd_pct = ((pow_cur - base) / base) * 100.0

        erd_pct = np.clip(erd_pct, -100.0, 200.0)
        li = compute_laterality_index(erd_pct, channel_names=channel_names)
        return erd_pct, li


def compute_laterality_index(
    erd_pct: np.ndarray,
    channel_names: Sequence[str] | None = None,
) -> float:
    """Compute sensorimotor laterality index LI = (ERD_L - ERD_R) / (|ERD_L| + |ERD_R| + eps).

    Negative LI indicates stronger left-hemisphere (C3) desynchronization (Right Fist).
    Positive LI indicates stronger right-hemisphere (C4) desynchronization (Left Fist).
    """
    names = list(channel_names) if channel_names is not None else STANDARD_64_CHANNELS[: len(erd_pct)]
    name_to_idx = {ch.upper(): i for i, ch in enumerate(names)}
    l_idx = [name_to_idx[ch] for ch in LEFT_MOTOR_ROI if ch in name_to_idx]
    r_idx = [name_to_idx[ch] for ch in RIGHT_MOTOR_ROI if ch in name_to_idx]
    if not l_idx or not r_idx:
        return 0.0
    erd_l = float(np.mean(erd_pct[l_idx]))
    erd_r = float(np.mean(erd_pct[r_idx]))
    return float((erd_l - erd_r) / (abs(erd_l) + abs(erd_r) + 1e-6))


class InverseKernelBuilder:
    """Precomputes a fast sLORETA-standardized minimum-norm kernel K (V, C).

    Single-frame 3D cortical source imaging reduces to one BLAS matmul: `K @ x` (<0.5 ms).
    Works fully offline using a physical radial-dipole forward lead-field over the cortical mesh.
    """

    def __init__(self, lambda2: float = 0.05, depth_exp: float = 2.0) -> None:
        self.lambda2 = float(lambda2)
        self.depth_exp = float(depth_exp)
        self.kernel: np.ndarray | None = None
        self.leadfield: np.ndarray | None = None

    def build(
        self,
        sensor_coords: np.ndarray,
        cortex_vertices: np.ndarray,
    ) -> np.ndarray:
        """Build sLORETA inverse kernel K (n_vertices, n_sensors)."""
        s_pts = np.asarray(sensor_coords, dtype=np.float64)
        v_pts = np.asarray(cortex_vertices, dtype=np.float64)
        n_s = s_pts.shape[0]
        n_v = v_pts.shape[0]

        # Physics-inspired radial dipole forward lead-field G (n_sensors, n_vertices)
        # g_ij ∝ 1 / (||r_i - r_j||^2 + eps)^(depth_exp/2) * cos(angle)
        diff = s_pts[:, np.newaxis, :] - v_pts[np.newaxis, :, :]  # (C, V, 3)
        dist_sq = np.sum(diff ** 2, axis=-1)
        scale = max(float(np.median(np.sqrt(np.sum(v_pts ** 2, axis=-1)))), 1e-3)
        eps = (0.18 * scale) ** 2

        v_norm = v_pts / (np.linalg.norm(v_pts, axis=-1, keepdims=True) + 1e-12)
        diff_norm = diff / (np.sqrt(dist_sq)[..., np.newaxis] + 1e-12)
        cos_theta = np.maximum(np.sum(diff_norm * v_norm[np.newaxis, :, :], axis=-1), 0.05)

        G = cos_theta / ((dist_sq + eps) ** (0.5 * self.depth_exp))
        # Column-normalize lead-field slightly for uniform cortical sensitivity
        col_norm = np.linalg.norm(G, axis=0, keepdims=True) + 1e-12
        G = G / (col_norm ** 0.5)
        self.leadfield = G

        # MNE kernel: W = G^T (G G^T + lambda^2 * trace(GG^T)/C * I)^{-1}
        GGt = G @ G.T
        alpha = self.lambda2 * float(np.trace(GGt) / max(n_s, 1))
        reg_inv = np.linalg.inv(GGt + alpha * np.eye(n_s))
        W = G.T @ reg_inv  # (V, C)

        # sLORETA standardization: divide each row v by sqrt(R_vv) where R_vv = W_v @ G_v
        r_diag = np.sum(W * G.T, axis=1)
        r_diag = np.maximum(r_diag, 1e-12)
        self.kernel = W / np.sqrt(r_diag)[:, np.newaxis]
        return self.kernel

    def project(self, sensor_values: np.ndarray) -> np.ndarray:
        """Map a (C,) sensor vector to (V,) standardized cortical source activations."""
        if self.kernel is None:
            raise RuntimeError("InverseKernelBuilder must call build() before project().")
        return self.kernel @ np.asarray(sensor_values, dtype=np.float64)
