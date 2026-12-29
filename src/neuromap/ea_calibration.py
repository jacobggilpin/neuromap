"""Cross-subject Euclidean Alignment (R^(-1/2)) and 10-trial few-shot L2 ridge head."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import numpy as np

from .config import LEFT_MOTOR_ROI, RIGHT_MOTOR_ROI, StimulusEvent
from .dsp import compute_real_spectrum


CALIBRATION_ROI_CHANNELS: list[str] = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4", "Fp1"]

GUIDED_10_TRIAL_SEQUENCE: list[str] = [
    "Rest", "Left Fist", "Right Fist", "Left Fist", "Rest",
    "Right Fist", "Left Fist", "Right Fist", "Left Fist", "Right Fist",
]

CLASS_ORDER: tuple[str, str, str] = ("Left Fist", "Rest", "Right Fist")


@dataclass
class EaCalibrationModel:
    roi_channel_names: list[str]
    roi_channel_indices: list[int]
    ea_whitening_matrix: np.ndarray  # (K, K) symmetric R^(-1/2)
    ea_condition_before: float
    ea_condition_after: float
    class_weights: np.ndarray  # (3, D + 1) with bias in last column
    feature_mean: np.ndarray  # (D,)
    feature_std: np.ndarray  # (D,)
    trial_count: int
    loo_accuracy_pct: int
    calibrated_at: str
    mode: str  # "guided_live" | "open_loop_events"


def resolve_roi_channels(channel_names: list[str]) -> tuple[list[str], list[int]]:
    upper_map = {ch.upper(): i for i, ch in enumerate(channel_names)}
    names: list[str] = []
    indices: list[int] = []
    for target in CALIBRATION_ROI_CHANNELS:
        idx = upper_map.get(target.upper())
        if idx is not None:
            names.append(channel_names[idx])
            indices.append(idx)
    if len(indices) < 2:
        count = min(8, len(channel_names))
        names = channel_names[:count]
        indices = list(range(count))
    return names, indices


def _compute_cov_matrix(roi_window: np.ndarray) -> np.ndarray:
    x = np.asarray(roi_window, dtype=np.float64)
    k, n_t = x.shape
    centered = x - np.mean(x, axis=1, keepdims=True)
    cov = (centered @ centered.T) / max(1, n_t - 1)
    avg_diag = max(1e-4, float(np.trace(cov)) / max(1, k))
    return 0.92 * cov + 0.08 * avg_diag * np.eye(k, dtype=np.float64)


def _compute_inv_sqrt_matrix(mean_cov: np.ndarray) -> tuple[np.ndarray, float]:
    evals, vecs = np.linalg.eigh(mean_cov)
    evals = np.maximum(evals, 1e-6)
    inv_sqrt = (vecs * (1.0 / np.sqrt(evals))) @ vecs.T
    cond = float(np.max(evals) / max(1e-6, float(np.min(evals))))
    return inv_sqrt, cond


def apply_ea_whitening(roi_window: np.ndarray, whitening_matrix: np.ndarray) -> np.ndarray:
    return (whitening_matrix @ np.asarray(roi_window, dtype=np.float64)).astype(np.float32)


def _band_avg(freqs: np.ndarray, power: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs <= hi)
    return float(np.mean(power[mask])) if np.any(mask) else 1e-6


def extract_few_shot_embedding(
    roi_window: np.ndarray, roi_channel_names: list[str], sfreq: float
) -> np.ndarray:
    """Extract 8-D spectral & spatial motor-imagery embedding from aligned ROI window."""
    k = roi_window.shape[0]
    mu_pow = np.zeros(k, dtype=np.float64)
    beta_pow = np.zeros(k, dtype=np.float64)
    theta_pow = np.zeros(k, dtype=np.float64)

    for c in range(k):
        freqs, power = compute_real_spectrum(roi_window[c], sfreq)
        theta_pow[c] = _band_avg(freqs, power, 4.0, 7.5)
        mu_pow[c] = _band_avg(freqs, power, 8.0, 12.5)
        beta_pow[c] = _band_avg(freqs, power, 13.0, 30.0)

    left_set = {s.upper() for s in LEFT_MOTOR_ROI}
    right_set = {s.upper() for s in RIGHT_MOTOR_ROI}
    left_idx = [i for i, ch in enumerate(roi_channel_names) if ch.upper() in left_set]
    right_idx = [i for i, ch in enumerate(roi_channel_names) if ch.upper() in right_set]

    global_mu = float(np.mean(mu_pow))
    global_beta = float(np.mean(beta_pow))
    global_theta = float(np.mean(theta_pow))

    mu_l = float(np.mean(mu_pow[left_idx])) if left_idx else float(mu_pow[0])
    beta_l = float(np.mean(beta_pow[left_idx])) if left_idx else float(beta_pow[0])
    mu_r = float(np.mean(mu_pow[right_idx])) if right_idx else float(mu_pow[min(1, k - 1)])
    beta_r = float(np.mean(beta_pow[right_idx])) if right_idx else float(beta_pow[min(1, k - 1)])

    log_mu_l = float(np.log(mu_l + 1e-6))
    log_mu_r = float(np.log(mu_r + 1e-6))
    log_beta_l = float(np.log(beta_l + 1e-6))
    log_beta_r = float(np.log(beta_r + 1e-6))
    lat = (mu_l - mu_r) / (mu_l + mu_r + 1e-6)
    engagement = float(np.log((global_beta + 1e-6) / (global_mu + global_theta + 1e-6)))

    return np.array(
        [log_mu_l, log_mu_r, log_beta_l, log_beta_r, log_mu_l - log_mu_r, log_beta_l - log_beta_r, lat, engagement],
        dtype=np.float64,
    )


def _fit_ovr_ridge(x_norm: np.ndarray, labels: list[str], lam: float = 1.5) -> np.ndarray:
    n, d = x_norm.shape
    x_aug = np.hstack([x_norm, np.ones((n, 1), dtype=np.float64)])
    reg = np.eye(d + 1, dtype=np.float64) * lam
    reg[-1, -1] = 1e-4
    gram = x_aug.T @ x_aug + reg
    weights = np.zeros((3, d + 1), dtype=np.float64)
    for c_idx, cls in enumerate(CLASS_ORDER):
        y = np.array([1.0 if lbl == cls else -1.0 for lbl in labels], dtype=np.float64)
        weights[c_idx] = np.linalg.solve(gram, x_aug.T @ y)
    return weights


def predict_few_shot_probabilities(
    aligned_embedding: np.ndarray, model: EaCalibrationModel
) -> dict[str, float]:
    norm_val = (aligned_embedding - model.feature_mean) / model.feature_std
    x_aug = np.append(norm_val, 1.0)
    logits = (model.class_weights @ x_aug) * 2.2
    exps = np.exp(logits - float(np.max(logits)))
    probs = exps / float(np.sum(exps))
    return {CLASS_ORDER[i]: float(probs[i]) for i in range(3)}


def fit_ea_calibration_model(
    trials: list[tuple[str, np.ndarray]],
    roi_channel_names: list[str],
    roi_channel_indices: list[int],
    sfreq: float,
    mode: str,
) -> EaCalibrationModel:
    """Fit EA whitening matrix R^(-1/2), 3-class Ridge head, and LOO CV accuracy."""
    n_trials = len(trials)
    k = len(roi_channel_names)
    mean_cov = np.zeros((k, k), dtype=np.float64)
    for _lbl, win in trials:
        mean_cov += _compute_cov_matrix(win) / max(1, n_trials)

    inv_sqrt, cond_before = _compute_inv_sqrt_matrix(mean_cov)

    aligned_cov = np.zeros((k, k), dtype=np.float64)
    embs: list[np.ndarray] = []
    labels: list[str] = []
    for lbl, win in trials:
        aligned_win = apply_ea_whitening(win, inv_sqrt)
        aligned_cov += _compute_cov_matrix(aligned_win) / max(1, n_trials)
        embs.append(extract_few_shot_embedding(aligned_win, roi_channel_names, sfreq))
        labels.append(lbl)

    _, cond_after = _compute_inv_sqrt_matrix(aligned_cov)
    x = np.vstack(embs)
    f_mean = np.mean(x, axis=0)
    f_std = np.maximum(np.std(x, axis=0), 1e-4)
    x_norm = (x - f_mean) / f_std

    weights = _fit_ovr_ridge(x_norm, labels, lam=1.5)

    correct = 0
    if n_trials >= 4:
        for hold in range(n_trials):
            mask = np.ones(n_trials, dtype=bool)
            mask[hold] = False
            tr_labels = [labels[i] for i in range(n_trials) if i != hold]
            loo_w = _fit_ovr_ridge(x_norm[mask], tr_labels, lam=1.5)
            x_test = np.append(x_norm[hold], 1.0)
            pred_cls = CLASS_ORDER[int(np.argmax(loo_w @ x_test))]
            if pred_cls == labels[hold]:
                correct += 1

    return EaCalibrationModel(
        roi_channel_names=roi_channel_names,
        roi_channel_indices=roi_channel_indices,
        ea_whitening_matrix=inv_sqrt,
        ea_condition_before=round(cond_before, 1),
        ea_condition_after=round(cond_after, 2),
        class_weights=weights,
        feature_mean=f_mean,
        feature_std=f_std,
        trial_count=n_trials,
        loo_accuracy_pct=int(round((correct / max(1, n_trials)) * 100)),
        calibrated_at=datetime.now().strftime("%H:%M:%S"),
        mode=mode,
    )


def fit_instant_open_loop_ea_calibration(
    active_channels: np.ndarray,
    channel_names: list[str],
    events: list[StimulusEvent],
    sfreq: float,
) -> EaCalibrationModel | None:
    """Extract up to 10 balanced T0/T1/T2 cue epochs from recording and fit EA model."""
    names, indices = resolve_roi_channels(channel_names)
    if len(indices) < 2 or len(events) < 3:
        return None

    win_samples = max(64, int(round(sfreq * 2.0)))
    buckets: dict[str, list[StimulusEvent]] = {"Left Fist": [], "Right Fist": [], "Rest": []}
    for ev in events:
        if ev.event_id == "T1":
            buckets["Left Fist"].append(ev)
        elif ev.event_id == "T2":
            buckets["Right Fist"].append(ev)
        elif ev.event_id == "T0":
            buckets["Rest"].append(ev)

    picked: list[tuple[str, StimulusEvent]] = []
    for i in range(4):
        if i < len(buckets["Left Fist"]):
            picked.append(("Left Fist", buckets["Left Fist"][i]))
        if i < len(buckets["Right Fist"]):
            picked.append(("Right Fist", buckets["Right Fist"][i]))
        if i < 2 and i < len(buckets["Rest"]):
            picked.append(("Rest", buckets["Rest"][i]))

    total_samples = active_channels.shape[1]
    trials: list[tuple[str, np.ndarray]] = []
    for lbl, ev in picked[:10]:
        mid = (ev.start_sample + ev.end_sample) // 2
        start = max(0, min(total_samples - win_samples, mid - win_samples // 2))
        end = min(total_samples, start + win_samples)
        if end - start < 32:
            continue
        trials.append((lbl, active_channels[indices, start:end]))

    if len(trials) < 4:
        return None
    return fit_ea_calibration_model(trials, names, indices, sfreq, mode="open_loop_events")
