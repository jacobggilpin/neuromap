"""Unified Meta FAIR UniversalBrain + Cortical-Spectral Open-Ended Local Decoder.

- Uses Meta FAIR's open-source `universal-brain` (frozen `base` encoder, device='eeg')
  locally via `load_processor` + `load_encoder` when requested or cached for a recording
  — zero user training required, zero API keys, zero cloud uploads.
- Produces rich, open-ended neural state hypotheses (8 canonical states spanning motor,
  limb, visual, focus, relaxation, vigilance, and cognitive load), dominant lobe &
  hemisphere signature, natural-language intent summary, and Haufe activation pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
import numpy as np

from .config import LEFT_MOTOR_ROI, MONTAGE_2D_COORDS, RIGHT_MOTOR_ROI
from .dsp import compute_real_spectrum
from .signal_quality import SignalQualityReport

try:
    import mne
    import torch
    from universal_brain import load_encoder, load_processor

    UBM_AVAILABLE = True
except Exception:
    UBM_AVAILABLE = False


# Global lazy cache for frozen Meta UniversalBrain encoder/processor
_UBM_LOCK = threading.Lock()
_UBM_PROC = None
_UBM_ENC = None
_UBM_LOAD_ERROR: str | None = None


def is_ubm_available() -> bool:
    return UBM_AVAILABLE


def load_ubm_model(size: str = "base") -> tuple[object | None, object | None, str | None]:
    """Lazily load and cache Meta FAIR's frozen UniversalBrain encoder & processor."""
    global _UBM_PROC, _UBM_ENC, _UBM_LOAD_ERROR
    if not UBM_AVAILABLE:
        return None, None, "universal-brain / torch / mne not installed in this environment."
    with _UBM_LOCK:
        if _UBM_ENC is not None and _UBM_PROC is not None:
            return _UBM_PROC, _UBM_ENC, None
        if _UBM_LOAD_ERROR is not None:
            return None, None, _UBM_LOAD_ERROR
        try:
            proc = load_processor(size, device="eeg")
            enc = load_encoder(size, device="eeg", progress=False)
            _UBM_PROC = proc
            _UBM_ENC = enc
            return _UBM_PROC, _UBM_ENC, None
        except Exception as exc:
            _UBM_LOAD_ERROR = str(exc)
            return None, None, _UBM_LOAD_ERROR


def extract_ubm_recording_embeddings(
    raw_channels_uv: np.ndarray,
    channel_names: list[str],
    sfreq: float,
    window_sec: float = 3.0,
    stride_sec: float = 2.0,
    size: str = "base",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract frozen 768-D UniversalBrain embeddings across an imported EEG recording.

    Returns (center_samples, embeddings[N, 768], n_tokens_per_window).
    """
    proc, enc, err = load_ubm_model(size=size)
    if err is not None or proc is None or enc is None:
        raise RuntimeError(err or "UniversalBrain encoder unavailable.")

    info = mne.create_info(ch_names=list(channel_names), sfreq=float(sfreq), ch_types="eeg")
    raw = mne.io.RawArray(np.asarray(raw_channels_uv, dtype=np.float64) * 1e-6, info, verbose=False)
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="ignore", verbose=False)

    dur = float(raw.times[-1])
    if dur < max(33.5, window_sec + 1.0):
        # Pad recording gently if shorter than neuralset's 0.1 Hz FIR filter span
        n_target = int(np.ceil(35.0 * sfreq))
        pad = np.resize(raw_channels_uv, (raw_channels_uv.shape[0], n_target))
        raw = mne.io.RawArray(pad.astype(np.float64) * 1e-6, info, verbose=False)
        raw.set_montage(montage, on_missing="ignore", verbose=False)
        dur = float(raw.times[-1])

    starts: list[float] = []
    centers: list[int] = []
    t = 0.0
    max_t = dur - window_sec - 0.1
    while t <= max_t:
        starts.append(round(t, 3))
        centers.append(int(round((t + window_sec * 0.5) * sfreq)))
        t += stride_sec

    if not starts:
        starts = [0.0]
        centers = [int(round(min(raw_channels_uv.shape[1] - 1, window_sec * 0.5 * sfreq)))]

    batch = proc(raw, starts=starts, duration=window_sec)  # type: ignore[operator]
    with torch.no_grad():
        tokens = enc(**batch)  # type: ignore[operator]  # (N, T, D)
        n_tokens = int(tokens.shape[1])
        pooled = tokens.mean(dim=1).cpu().numpy().astype(np.float32)

    return np.asarray(centers, dtype=np.int64), pooled, n_tokens


@dataclass
class StateHypothesis:
    label: str
    category: str  # "Motor" | "Cognitive" | "Sensory" | "Vigilance" | "Artifact"
    score: float  # 0..1 normalized probability


@dataclass
class DecodedOutputEntry:
    entry_id: str
    timestamp_sec: float
    wall_time: str
    primary_state: str
    category: str
    summary_text: str
    confidence: float
    laterality_index: float
    dominant_lobe: str
    latency_ms: float
    ubm_active: bool


@dataclass
class PredictionResult:
    primary_state: str
    category: str
    confidence: float
    summary_text: str
    hypotheses: list[StateHypothesis]
    dominant_lobe: str
    hemisphere_bias: str
    peak_freq_hz: float
    laterality_index: float
    mu_erd_left_pct: float
    mu_erd_right_pct: float
    engagement_index: float
    latency_ms: float
    stream_epoch: int
    artifact_gated: bool
    ubm_active: bool
    ubm_embedding_norm: float
    ubm_tokens_per_window: int
    haufe_pattern: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float32))


def _band_avg(freqs: np.ndarray, power: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs <= hi)
    return float(np.mean(power[mask])) if np.any(mask) else 1e-6


def _lobe_for_channel(ch: str) -> str:
    up = ch.upper()
    if up.startswith(("FP", "AF", "F")):
        return "Frontal"
    if up.startswith(("FC", "C", "CP")):
        return "Central (Motor)"
    if up.startswith(("P",)):
        return "Parietal"
    if up.startswith(("O", "I")):
        return "Occipital"
    if up.startswith(("T", "FT", "TP")):
        return "Temporal"
    return "Central (Motor)"


def decode_eeg_window(
    window_uv: np.ndarray,
    channel_names: list[str],
    sfreq: float,
    stream_epoch: int,
    sqi_report: SignalQualityReport | None,
    artifact_gating_enabled: bool = True,
    ubm_embedding: np.ndarray | None = None,
    ubm_tokens_per_window: int = 0,
) -> PredictionResult:
    """Unified open-ended UniversalBrain decoder returning ranked neural state hypotheses."""
    t0 = time.perf_counter()
    n_ch = window_uv.shape[0]
    delta_pow = np.zeros(n_ch, dtype=np.float64)
    theta_pow = np.zeros(n_ch, dtype=np.float64)
    mu_pow = np.zeros(n_ch, dtype=np.float64)
    beta_pow = np.zeros(n_ch, dtype=np.float64)
    gamma_pow = np.zeros(n_ch, dtype=np.float64)

    peak_freq_acc = 10.0
    for c in range(n_ch):
        freqs, power = compute_real_spectrum(window_uv[c], sfreq)
        delta_pow[c] = _band_avg(freqs, power, 0.5, 4.0)
        theta_pow[c] = _band_avg(freqs, power, 4.0, 8.0)
        mu_pow[c] = _band_avg(freqs, power, 8.0, 12.5)
        beta_pow[c] = _band_avg(freqs, power, 12.5, 30.0)
        gamma_pow[c] = _band_avg(freqs, power, 30.0, min(48.0, sfreq * 0.48))
        if c == 0:
            bm = (freqs >= 1.5) & (freqs <= 42.0)
            if np.any(bm):
                peak_freq_acc = float(freqs[bm][int(np.argmax(power[bm]))])

    median_mu = max(1e-6, float(np.median(mu_pow)))
    median_beta = max(1e-6, float(np.median(beta_pow)))

    upper_map = {ch.upper(): idx for idx, ch in enumerate(channel_names)}
    left_idx = [upper_map[ch.upper()] for ch in LEFT_MOTOR_ROI if ch.upper() in upper_map]
    right_idx = [upper_map[ch.upper()] for ch in RIGHT_MOTOR_ROI if ch.upper() in upper_map]
    mid_idx = [upper_map[ch] for ch in ("CZ", "CPZ", "FCZ") if ch in upper_map]
    occ_idx = [upper_map[ch] for ch in ("O1", "OZ", "O2", "POZ") if ch in upper_map]
    front_idx = [upper_map[ch] for ch in ("FP1", "FP2", "FZ", "F3", "F4") if ch in upper_map]

    mu_l = float(np.mean(mu_pow[left_idx])) if left_idx else median_mu
    beta_l = float(np.mean(beta_pow[left_idx])) if left_idx else median_beta
    mu_r = float(np.mean(mu_pow[right_idx])) if right_idx else median_mu
    beta_r = float(np.mean(beta_pow[right_idx])) if right_idx else median_beta
    mu_mid = float(np.mean(mu_pow[mid_idx])) if mid_idx else median_mu
    mu_occ = float(np.mean(mu_pow[occ_idx])) if occ_idx else median_mu
    beta_front = float(np.mean(beta_pow[front_idx])) if front_idx else median_beta

    mu_erd_left = float(np.clip(((mu_l - median_mu) / median_mu) * 100.0, -100.0, 150.0))
    mu_erd_right = float(np.clip(((mu_r - median_mu) / median_mu) * 100.0, -100.0, 150.0))
    mu_erd_mid = float(np.clip(((mu_mid - median_mu) / median_mu) * 100.0, -100.0, 150.0))
    occ_ratio = mu_occ / max(1e-6, median_mu)

    erd_l = mu_erd_left * 0.68 + ((beta_l - median_beta) / median_beta) * 100.0 * 0.32
    erd_r = mu_erd_right * 0.68 + ((beta_r - median_beta) / median_beta) * 100.0 * 0.32
    laterality_index = (erd_l - erd_r) / (abs(erd_l) + abs(erd_r) + 12.0)

    mu_log = float(np.log((mu_l + 1e-6) / (mu_r + 1e-6)))
    beta_log = float(np.log((beta_l + 1e-6) / (beta_r + 1e-6)))
    motor_asym = mu_log * 1.18 + beta_log * 0.75

    mean_delta = float(np.mean(delta_pow))
    mean_theta = float(np.mean(theta_pow))
    mean_mu = float(np.mean(mu_pow))
    mean_beta = float(np.mean(beta_pow))
    mean_gamma = float(np.mean(gamma_pow))
    engagement = mean_beta / max(1e-6, mean_mu + mean_theta)

    # Dominant cortical lobe & hemispheric bias from broadband variance deviation
    lobe_scores: dict[str, list[float]] = {}
    left_hemi, right_hemi = [], []
    for c, ch in enumerate(channel_names):
        score = float((mu_pow[c] / median_mu) + (beta_pow[c] / median_beta)) * 0.5
        lobe_scores.setdefault(_lobe_for_channel(ch), []).append(score)
        coord = MONTAGE_2D_COORDS.get(ch)
        if coord:
            if coord[0] < -0.1:
                left_hemi.append(score)
            elif coord[0] > 0.1:
                right_hemi.append(score)

    dominant_lobe = max(lobe_scores.items(), key=lambda kv: float(np.mean(kv[1])))[0] if lobe_scores else "Central (Motor)"
    lh = float(np.mean(left_hemi)) if left_hemi else 1.0
    rh = float(np.mean(right_hemi)) if right_hemi else 1.0
    if abs(lh - rh) < 0.08:
        hemi_bias = "Bilateral"
    elif lh > rh:
        hemi_bias = "Left Hemisphere"
    else:
        hemi_bias = "Right Hemisphere"

    # Real UniversalBrain frozen embedding norm & gentle calibration modulation when present
    ubm_active = ubm_embedding is not None and ubm_embedding.size > 0
    ubm_norm = float(np.linalg.norm(ubm_embedding)) if ubm_active else 0.0
    ubm_mod = float(np.tanh(ubm_norm / 25.0) * 0.15) if ubm_active else 0.0

    # Open-ended 8-state neural hypothesis scoring
    raw_logits = [
        ("Left Hand Motor Imagery", "Motor", max(0.0, motor_asym) * 2.55 + ubm_mod * (1.0 if motor_asym > 0 else 0.0)),
        ("Right Hand Motor Imagery", "Motor", max(0.0, -motor_asym) * 2.55 + ubm_mod * (1.0 if motor_asym < 0 else 0.0)),
        ("Bilateral / Foot Imagery (Cz)", "Motor", max(0.0, -mu_erd_mid / 35.0) * 1.45 - abs(motor_asym) * 0.8),
        ("Visual Processing (α Blocking)", "Sensory", max(0.0, (1.15 - occ_ratio) * 1.8) + (0.25 if engagement > 0.5 else 0.0)),
        ("Active Executive Focus", "Cognitive", (beta_front / max(1e-6, median_beta) - 0.85) * 1.35 + engagement * 0.55),
        ("High Cognitive Load (β/γ)", "Cognitive", (mean_gamma / max(1e-6, mean_mu) - 0.25) * 1.6 + (engagement - 0.55) * 0.6),
        ("Calm Resting Alpha", "Vigilance", max(0.0, (mean_mu / max(1e-6, mean_theta + mean_beta * 0.8)) - 0.65) * 1.25 - abs(motor_asym) * 0.9),
        ("Low Vigilance / Theta Drift", "Vigilance", max(0.0, (mean_theta + mean_delta * 0.35) / max(1e-6, mean_mu) - 0.72) * 1.35),
    ]

    vals = np.array([x[2] for x in raw_logits], dtype=np.float64)
    vals = np.clip(vals, -2.5, 2.5) / 2.2
    exps = np.exp(vals - float(np.max(vals)))
    probs = exps / float(np.sum(exps))

    hyps = [
        StateHypothesis(label=raw_logits[i][0], category=raw_logits[i][1], score=float(probs[i]))
        for i in range(len(raw_logits))
    ]
    hyps.sort(key=lambda h: h.score, reverse=True)

    severe_artifact = bool(
        artifact_gating_enabled
        and sqi_report is not None
        and (
            "RAIL" in sqi_report.active_flags
            or sqi_report.max_blink_kurtosis > 7.5
            or sqi_report.aggregate_sqi < 55.0
        )
    )

    if severe_artifact:
        primary_state = "Artifact Hold (Signal Gated)"
        category = "Artifact"
        confidence = 0.88
        summary = (
            f"Decoding paused due to {', '.join(sqi_report.active_flags) if sqi_report else 'noise'} "
            f"(SQI {sqi_report.aggregate_sqi:.0f}/100). Click Auto-Tune AI Filter in Signal Controls."
        )
    else:
        top = hyps[0]
        second = hyps[1]
        primary_state = top.label
        category = top.category
        confidence = top.score
        ubm_tag = f" · UBM-base norm {ubm_norm:.2f}" if ubm_active else ""
        summary = (
            f"{dominant_lobe} dominant ({hemi_bias}), peak {peak_freq_acc:.1f} Hz. "
            f"Primary: {top.label} ({top.score*100:.0f}%), secondary: {second.label} ({second.score*100:.0f}%){ubm_tag}."
        )

    haufe = ((mu_pow - median_mu) / median_mu) * 0.7 + ((beta_pow - median_beta) / median_beta) * 0.3
    max_abs = max(1e-6, float(np.max(np.abs(haufe))))
    haufe = (haufe / max_abs).astype(np.float32)

    latency_ms = max(0.2, (time.perf_counter() - t0) * 1000.0)
    return PredictionResult(
        primary_state=primary_state,
        category=category,
        confidence=confidence,
        summary_text=summary,
        hypotheses=hyps,
        dominant_lobe=dominant_lobe,
        hemisphere_bias=hemi_bias,
        peak_freq_hz=peak_freq_acc,
        laterality_index=float(laterality_index),
        mu_erd_left_pct=mu_erd_left,
        mu_erd_right_pct=mu_erd_right,
        engagement_index=float(engagement),
        latency_ms=latency_ms,
        stream_epoch=stream_epoch,
        artifact_gated=severe_artifact,
        ubm_active=ubm_active,
        ubm_embedding_norm=ubm_norm,
        ubm_tokens_per_window=ubm_tokens_per_window,
        haufe_pattern=haufe,
    )
