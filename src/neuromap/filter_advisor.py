"""100% local, zero-API-key DSP & FastICA Filter Advisor engine.

Replaces the web app's remote Gemini /api/ai/recommend-filters endpoint with
deterministic, scientifically grounded spectral & SQI diagnostics computed locally.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ICA_PRESETS
from .dsp import DspFilterConfig, PsdResult
from .signal_quality import SignalQualityReport


TASK_GOALS: tuple[str, ...] = (
    "Motor Imagery (mu/beta ERD 8–30 Hz)",
    "General Clean EEG (Broadband 1–40 Hz)",
    "Sleep & Vigilance (Delta / Theta / Alpha)",
    "Aggressive Artifact Suppression (EOG + EMG)",
)


@dataclass(frozen=True)
class FilterRecommendation:
    id: str
    title: str
    target_use_case: str
    low_hz: float
    high_hz: float
    notch_hz: float
    ica_enabled: bool
    ica_preset: str
    expected_snr_gain_db: float
    rationale: str
    tradeoff: str


@dataclass(frozen=True)
class FilterAdviceResult:
    diagnosis_summary: str
    recommendations: list[FilterRecommendation]


def analyze_filters_locally(
    sfreq: float,
    n_channels: int,
    task_goal: str,
    current_filters: DspFilterConfig,
    sqi: SignalQualityReport | None,
    psd: PsdResult,
) -> FilterAdviceResult:
    """Analyze live SQI + PSD metrics locally and return 3 ranked DSP/ICA pipelines."""
    nyq = max(40.0, sfreq * 0.5)
    safe_high_cap = min(nyq - 2.0, 48.0)

    agg_sqi = sqi.aggregate_sqi if sqi else 85.0
    line_ratio = sqi.max_line_noise_ratio if sqi else 0.05
    emg_ratio = sqi.max_emg_ratio if sqi else 0.2
    blink_kurt = sqi.max_blink_kurtosis if sqi else 1.5
    flags = sqi.active_flags if sqi else []

    bp = psd.band_powers_pct
    notch_hz = current_filters.notch_hz if current_filters.notch_hz in (50.0, 60.0) else (60.0 if nyq > 62.0 else 50.0)
    if notch_hz >= nyq - 1.0:
        notch_hz = 0.0

    issues: list[str] = []
    if line_ratio >= 0.20 or "LINE_NOISE" in flags:
        issues.append(f"line hum ({line_ratio*100:.0f}% peak ratio)")
    if emg_ratio >= 0.75 or "EMG" in flags:
        issues.append(f"temporal EMG ({emg_ratio:.2f} ratio)")
    if blink_kurt >= 4.8 or "BLINK" in flags:
        issues.append(f"frontal blinks (kurtosis {blink_kurt:.1f})")
    if bp.delta > 35.0:
        issues.append(f"low-frequency drift ({bp.delta:.0f}% delta)")

    issue_str = ", ".join(issues) if issues else "minor residual broadband noise"
    diagnosis = (
        f"Local diagnostic across {n_channels} ch @ {sfreq:.0f} Hz (SQI {agg_sqi:.0f}/100, peak {psd.peak_freq_hz:.1f} Hz): "
        f"detected {issue_str}. Ranked 3 zero-phase Butterworth + FastICA pipelines below."
    )

    ica_needed = blink_kurt >= 4.2 or "BLINK" in flags or "SACCADE" in flags or agg_sqi < 78.0
    strong_emg = emg_ratio >= 0.85 or "EMG" in flags
    line_bonus = 2.6 if line_ratio >= 0.22 else 0.9
    emg_bonus = 2.4 if strong_emg else 0.8
    blink_bonus = 2.2 if ica_needed else 0.6

    if "Sleep" in task_goal:
        primary = FilterRecommendation(
            id="rec_sleep_primary",
            title="Vigilance & Slow-Wave Preservation",
            target_use_case="Delta / Theta / Alpha Staging",
            low_hz=0.5,
            high_hz=round(min(safe_high_cap, 30.0), 1),
            notch_hz=notch_hz,
            ica_enabled=ica_needed,
            ica_preset=ICA_PRESETS[0],
            expected_snr_gain_db=round(1.8 + line_bonus + blink_bonus * 0.7, 1),
            rationale="0.5 Hz HPF preserves slow-wave delta/theta rhythms while the 30 Hz LPF suppresses muscle hiss.",
            tradeoff="Retains slight baseline sway compared to a 1.0+ Hz motor imagery HPF.",
        )
    elif "Aggressive" in task_goal:
        primary = FilterRecommendation(
            id="rec_aggressive_primary",
            title="Aggressive EOG + EMG Cleanup",
            target_use_case="Noisy Headset / Artifact Suppression",
            low_hz=2.0,
            high_hz=round(min(safe_high_cap, 32.0), 1),
            notch_hz=notch_hz,
            ica_enabled=True,
            ica_preset=ICA_PRESETS[2],
            expected_snr_gain_db=round(3.4 + line_bonus + emg_bonus + blink_bonus * 0.8, 1),
            rationale="Combines tight 2–32 Hz zero-phase filtering with IC0+IC1+IC2 spatial projection for blinks, saccades, and jaw EMG.",
            tradeoff="Attenuates gamma >32 Hz and attenuates slow cortical potentials below 2 Hz.",
        )
    elif "General" in task_goal:
        primary = FilterRecommendation(
            id="rec_broadband_primary",
            title="Balanced Broadband EEG (1–40 Hz)",
            target_use_case="General Clean Visualization & Decoding",
            low_hz=1.0,
            high_hz=round(min(safe_high_cap, 40.0), 1),
            notch_hz=notch_hz,
            ica_enabled=ica_needed,
            ica_preset=ICA_PRESETS[1] if strong_emg else ICA_PRESETS[0],
            expected_snr_gain_db=round(2.1 + line_bonus + blink_bonus * 0.8, 1),
            rationale="Removes DC/sweat drift below 1 Hz and line noise while keeping theta, alpha, beta, and low-gamma bands intact.",
            tradeoff="Allows some 30–40 Hz temporal EMG bursts if FastICA IC2 is not enabled.",
        )
    else:
        primary = FilterRecommendation(
            id="rec_mi_primary",
            title="Sensorimotor ERD Optimal (8–30 Hz)",
            target_use_case="Motor Imagery (C3/C4 μ & β)",
            low_hz=4.0 if bp.delta > 32.0 else 7.0,
            high_hz=round(min(safe_high_cap, 30.0 if strong_emg else 32.0), 1),
            notch_hz=notch_hz,
            ica_enabled=True if (ica_needed or strong_emg) else False,
            ica_preset=ICA_PRESETS[1] if ica_needed else ICA_PRESETS[0],
            expected_snr_gain_db=round(3.1 + line_bonus + emg_bonus * 0.7 + blink_bonus * 0.8, 1),
            rationale="Isolates the contralateral mu (8–12.5 Hz) and beta (13–30 Hz) motor rhythms while rejecting drift and high-frequency EMG.",
            tradeoff="Suppresses delta/theta vigilance cues outside the motor imagery band.",
        )

    alt_clean = FilterRecommendation(
        id="rec_alt_balanced",
        title="Clean Broadband + Ocular ICA",
        target_use_case="Balanced Multi-Band Inspection",
        low_hz=1.0,
        high_hz=round(min(safe_high_cap, 38.0), 1),
        notch_hz=notch_hz,
        ica_enabled=True,
        ica_preset=ICA_PRESETS[1],
        expected_snr_gain_db=round(2.4 + line_bonus + blink_bonus, 1),
        rationale="Keeps full clinical EEG spectrum (1–38 Hz) while subtracting frontal blink (IC0) and saccade (IC1) dipoles.",
        tradeoff="Slightly higher residual high-frequency variance than a 30 Hz low-pass.",
    )

    alt_strict = FilterRecommendation(
        id="rec_alt_strict",
        title="High-SNR Narrowband + Full ICA",
        target_use_case="Peak Noise Rejection",
        low_hz=8.0,
        high_hz=round(min(safe_high_cap, 28.0), 1),
        notch_hz=notch_hz,
        ica_enabled=True,
        ica_preset=ICA_PRESETS[2],
        expected_snr_gain_db=round(3.8 + line_bonus + emg_bonus + blink_bonus * 0.6, 1),
        rationale="Tightest motor-band passband with full EOG/EMG subspace cleaning for maximum stability during noisy sessions.",
        tradeoff="Removes low-frequency baseline, theta/alpha-slow, and gamma information.",
    )

    return FilterAdviceResult(
        diagnosis_summary=diagnosis,
        recommendations=[primary, alt_clean, alt_strict],
    )
