"""Adaptive closed-loop neurofeedback & session drift guard engine."""

from __future__ import annotations

from dataclasses import dataclass, field

from .decoder import PredictionResult
from .dsp import PsdResult
from .signal_quality import SignalQualityReport


@dataclass(frozen=True)
class NeurofeedbackProtocol:
    id: str
    label: str
    target_description: str
    default_threshold: int


NEUROFEEDBACK_PROTOCOLS: tuple[NeurofeedbackProtocol, ...] = (
    NeurofeedbackProtocol(
        id="motor_erd",
        label="Motor Imagery ERD (8–30 Hz)",
        target_description="Rewards sustained contralateral C3/C4 mu/beta desynchronization.",
        default_threshold=62,
    ),
    NeurofeedbackProtocol(
        id="alpha_calm",
        label="Alpha Relaxation (8–12.5 Hz)",
        target_description="Rewards elevated alpha rhythm dominance with low high-frequency EMG.",
        default_threshold=58,
    ),
    NeurofeedbackProtocol(
        id="smr_focus",
        label="Sensorimotor Focus (Beta / Theta)",
        target_description="Rewards calm beta engagement while suppressing drowsy theta drift.",
        default_threshold=60,
    ),
)


@dataclass
class DriftSamplePoint:
    time_sec: float
    sqi: float
    non_stationarity_pct: int
    electrode_drift_pct: int
    neurofeedback_score: int


@dataclass
class DriftBaseline:
    mean_rms_uv: float
    mu_beta_pct: float
    sample_count: int


@dataclass
class DriftGuardStatus:
    history: list[DriftSamplePoint] = field(default_factory=list)
    baseline: DriftBaseline | None = None
    current_sqi: float = 100.0
    electrode_drift_pct: int = 0
    non_stationarity_pct: int = 0
    neurofeedback_score: int = 50
    in_target_zone: bool = False
    target_streak_sec: float = 0.0
    sqi_alert_active: bool = False
    drift_alert_active: bool = False
    recommended_action: str = "none"  # "none" | "refit_ica" | "retune_ai_filter"
    alert_message: str | None = None


def create_initial_drift_state() -> DriftGuardStatus:
    return DriftGuardStatus()


def compute_neurofeedback_score(
    protocol: str,
    psd: PsdResult,
    prediction: PredictionResult | None,
    sqi_report: SignalQualityReport | None,
) -> int:
    bp = psd.band_powers_pct
    sqi_factor = max(0.35, sqi_report.aggregate_sqi / 100.0) if sqi_report else 1.0

    if protocol == "motor_erd":
        if prediction and not prediction.artifact_gated:
            lat_mag = min(1.0, abs(prediction.laterality_index) * 2.1)
            motor_conf = max(
                prediction.probabilities.get("Left Fist", 0.0),
                prediction.probabilities.get("Right Fist", 0.0),
            )
            raw = (lat_mag * 45.0 + motor_conf * 65.0) * sqi_factor
        else:
            raw = 25.0 * sqi_factor
    elif protocol == "alpha_calm":
        emg_penalty = min(25.0, sqi_report.max_emg_ratio * 12.0) if sqi_report else 0.0
        raw = (bp.alpha_mu * 2.1 + 18.0 - emg_penalty) * sqi_factor
    else:
        ratio = bp.beta / max(4.0, bp.theta + bp.delta * 0.45)
        raw = min(100.0, ratio * 48.0 + 20.0) * sqi_factor

    return int(round(max(0.0, min(100.0, raw))))


def update_drift_guard_status(
    prev: DriftGuardStatus,
    time_sec: float,
    dt_sec: float,
    sqi_report: SignalQualityReport,
    psd: PsdResult,
    prediction: PredictionResult | None,
    protocol: str,
    threshold: int,
) -> DriftGuardStatus:
    mean_rms = sum(ch.rms_uv for ch in sqi_report.channels) / max(1, len(sqi_report.channels))
    cur_mu_beta = psd.band_powers_pct.alpha_mu + psd.band_powers_pct.beta

    baseline = prev.baseline
    if baseline is None:
        baseline = DriftBaseline(max(1.0, mean_rms), max(5.0, cur_mu_beta), 1)
    elif baseline.sample_count < 6 and sqi_report.aggregate_sqi >= 72.0:
        n = baseline.sample_count + 1
        baseline = DriftBaseline(
            mean_rms_uv=(baseline.mean_rms_uv * baseline.sample_count + mean_rms) / n,
            mu_beta_pct=(baseline.mu_beta_pct * baseline.sample_count + cur_mu_beta) / n,
            sample_count=n,
        )

    electrode_drift_pct = min(
        100, int(round((abs(mean_rms - baseline.mean_rms_uv) / max(2.0, baseline.mean_rms_uv)) * 100.0))
    )
    non_stationarity_pct = min(
        100, int(round((abs(cur_mu_beta - baseline.mu_beta_pct) / max(5.0, baseline.mu_beta_pct)) * 100.0))
    )

    nf_score = compute_neurofeedback_score(protocol, psd, prediction, sqi_report)
    in_target_zone = nf_score >= threshold and sqi_report.aggregate_sqi >= 65.0
    target_streak_sec = prev.target_streak_sec + dt_sec if in_target_zone else 0.0

    sqi_alert_active = sqi_report.aggregate_sqi < 70.0
    drift_alert_active = non_stationarity_pct >= 38 or electrode_drift_pct >= 45

    recommended_action = "none"
    alert_message: str | None = None
    if sqi_alert_active:
        has_ocular = "BLINK" in sqi_report.active_flags or sqi_report.max_blink_kurtosis > 5.5
        recommended_action = "refit_ica" if has_ocular else "retune_ai_filter"
        if has_ocular:
            alert_message = (
                f"SQI dropped to {round(sqi_report.aggregate_sqi)}/100 (ocular/blink artifact). "
                "Refit FastICA or run Local Filter Re-Tune."
            )
        else:
            flags = ", ".join(sqi_report.active_flags) or "noise"
            alert_message = (
                f"SQI dropped to {round(sqi_report.aggregate_sqi)}/100 ({flags}). "
                "Re-tune DSP filters with the Local Filter Advisor."
            )
    elif drift_alert_active:
        recommended_action = "retune_ai_filter"
        alert_message = (
            f"Baseline drift detected ({non_stationarity_pct}% μ/β shift, {electrode_drift_pct}% RMS shift). "
            "Consider re-calibrating EA or re-tuning filters."
        )

    history = prev.history[-89:] + [
        DriftSamplePoint(
            time_sec=time_sec,
            sqi=sqi_report.aggregate_sqi,
            non_stationarity_pct=non_stationarity_pct,
            electrode_drift_pct=electrode_drift_pct,
            neurofeedback_score=nf_score,
        )
    ]

    return DriftGuardStatus(
        history=history,
        baseline=baseline,
        current_sqi=sqi_report.aggregate_sqi,
        electrode_drift_pct=electrode_drift_pct,
        non_stationarity_pct=non_stationarity_pct,
        neurofeedback_score=nf_score,
        in_target_zone=in_target_zone,
        target_streak_sec=target_streak_sec,
        sqi_alert_active=sqi_alert_active,
        drift_alert_active=drift_alert_active,
        recommended_action=recommended_action,
        alert_message=alert_message,
    )
