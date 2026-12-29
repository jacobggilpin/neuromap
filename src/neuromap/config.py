"""Canonical 64-channel 10-05 montage, color palettes, LUTs, ROIs, and ICA presets."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


STANDARD_64_CHANNELS: list[str] = [
    "Fp1", "Fpz", "Fp2",
    "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
    "T9", "T10",
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "Oz", "O2",
    "Iz",
]

DEFAULT_SELECTED_CHANNELS: list[str] = ["Fp1", "C3", "Cz", "C4", "O1"]

LEFT_MOTOR_ROI: list[str] = ["C3", "FC3", "CP3", "C1"]
RIGHT_MOTOR_ROI: list[str] = ["C4", "FC4", "CP4", "C2"]

PALETTE_COLORS: list[str] = [
    "#4285F4", "#34A853", "#FBBC04", "#EA4335", "#00ACC1", "#AB47BC",
    "#26A69A", "#FF7043", "#5C6BC0", "#EC407A", "#66BB6A", "#29B6F6",
    "#FFA726", "#8D6E63", "#7E57C2", "#26C6DA", "#9CCC65", "#EF5350",
    "#42A5F5", "#FFCA28", "#78909C", "#D4E157", "#FF8A65", "#BA68C8",
]


@dataclass(frozen=True)
class EventStyle:
    name: str
    bg_dark: str
    bg_light: str
    border: str
    text: str


EVENT_COLOR_MAP: dict[str, EventStyle] = {
    "T0": EventStyle(
        name="Rest",
        bg_dark="rgba(138, 180, 248, 36)",
        bg_light="rgba(26, 115, 232, 31)",
        border="#4285F4",
        text="#8AB4F8",
    ),
    "T1": EventStyle(
        name="Left Fist",
        bg_dark="rgba(52, 211, 153, 51)",
        bg_light="rgba(13, 148, 136, 41)",
        border="#10B981",
        text="#34D399",
    ),
    "T2": EventStyle(
        name="Right Fist",
        bg_dark="rgba(251, 191, 36, 51)",
        bg_light="rgba(217, 119, 6, 41)",
        border="#F59E0B",
        text="#FBBF24",
    ),
}


@dataclass
class StimulusEvent:
    event_id: str
    label: str
    start_time: float
    end_time: float
    start_sample: int
    end_sample: int


MONTAGE_2D_COORDS: dict[str, tuple[float, float]] = {
    "Fp1": (-0.30, 0.85), "Fpz": (0.00, 0.88), "Fp2": (0.30, 0.85),
    "AF7": (-0.60, 0.70), "AF3": (-0.35, 0.68), "AFz": (0.00, 0.70), "AF4": (0.35, 0.68), "AF8": (0.60, 0.70),
    "F7": (-0.75, 0.50), "F5": (-0.52, 0.48), "F3": (-0.32, 0.47), "F1": (-0.12, 0.46),
    "Fz": (0.00, 0.46), "F2": (0.12, 0.46), "F4": (0.32, 0.47), "F6": (0.52, 0.48), "F8": (0.75, 0.50),
    "FT7": (-0.85, 0.25), "FC5": (-0.62, 0.24), "FC3": (-0.38, 0.24), "FC1": (-0.15, 0.24),
    "FCz": (0.00, 0.24), "FC2": (0.15, 0.24), "FC4": (0.38, 0.24), "FC6": (0.62, 0.24), "FT8": (0.85, 0.25),
    "T7": (-0.90, 0.00), "C5": (-0.68, 0.00), "C3": (-0.45, 0.00), "C1": (-0.20, 0.00),
    "Cz": (0.00, 0.00), "C2": (0.20, 0.00), "C4": (0.45, 0.00), "C6": (0.68, 0.00), "T8": (0.90, 0.00),
    "T9": (-0.96, -0.12), "T10": (0.96, -0.12),
    "TP7": (-0.85, -0.25), "CP5": (-0.62, -0.24), "CP3": (-0.38, -0.24), "CP1": (-0.15, -0.24),
    "CPz": (0.00, -0.24), "CP2": (0.15, -0.24), "CP4": (0.38, -0.24), "CP6": (0.62, -0.24), "TP8": (0.85, -0.25),
    "P7": (-0.75, -0.50), "P5": (-0.52, -0.48), "P3": (-0.32, -0.47), "P1": (-0.12, -0.46),
    "Pz": (0.00, -0.46), "P2": (0.12, -0.46), "P4": (0.32, -0.47), "P6": (0.52, -0.48), "P8": (0.75, -0.50),
    "PO7": (-0.60, -0.70), "PO3": (-0.35, -0.68), "POz": (0.00, -0.70), "PO4": (0.35, -0.68), "PO8": (0.60, -0.70),
    "O1": (-0.30, -0.85), "Oz": (0.00, -0.88), "O2": (0.30, -0.85), "Iz": (0.00, -0.96),
}

_CHANNEL_ALIASES: dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
    "A1": "T9",
    "A2": "T10",
    "M1": "T9",
    "M2": "T10",
}

_CANONICAL_UPPER_MAP: dict[str, str] = {ch.upper(): ch for ch in STANDARD_64_CHANNELS}


def normalize_channel_name(raw: str) -> str:
    """Normalize clinical/consumer 10-20 channel labels to canonical 10-05 names."""
    import re

    cleaned = raw.strip()
    cleaned = re.sub(r"^EEG\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[-_](REF|LE|AR|AVG|M1|M2|A1|A2)$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\.+$", "", cleaned).strip()
    upper = cleaned.upper()
    if upper in _CANONICAL_UPPER_MAP:
        return _CANONICAL_UPPER_MAP[upper]
    if upper in _CHANNEL_ALIASES:
        return _CHANNEL_ALIASES[upper]
    return cleaned or raw.strip()


ICA_PRESETS: tuple[str, ...] = (
    "Ocular / Blinks (IC0)",
    "Ocular + Saccades (IC0, IC1)",
    "Aggressive EOG + EMG (IC0, IC1, IC2)",
)


# Unified Coolwarm Diverging LUT (256 x RGBA):
# -V Deep Blue (#1E88E5) -> Cyan (#00E5FF) -> Neutral 0V (#1B202C) -> Coral (#FF6E40) -> +V Crimson (#E53935)
_COLORMAP_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
_COLORMAP_RGBA = np.array(
    [
        [30, 136, 229, 245],
        [0, 229, 255, 232],
        [27, 32, 44, 215],
        [255, 110, 64, 232],
        [229, 57, 53, 245],
    ],
    dtype=np.float64,
)


def _build_lut_256() -> np.ndarray:
    t = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    lut = np.zeros((256, 4), dtype=np.uint8)
    for ch in range(4):
        lut[:, ch] = np.clip(np.round(np.interp(t, _COLORMAP_STOPS, _COLORMAP_RGBA[:, ch])), 0, 255).astype(np.uint8)
    return lut


UNIFIED_LUT_256: np.ndarray = _build_lut_256()


def sample_coolwarm_rgb(norm: float) -> tuple[int, int, int]:
    """Sample RGB (0..255) from the unified coolwarm diverging colormap."""
    idx = int(round(max(0.0, min(1.0, norm)) * 255))
    r, g, b, _ = UNIFIED_LUT_256[idx]
    return int(r), int(g), int(b)
