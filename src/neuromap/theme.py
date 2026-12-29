"""Material 3 Dark (default) & Light themes matching the Neuromap web workstation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemePalette:
    is_dark: bool
    bg: str
    surface: str
    surface_alt: str
    surface_hover: str
    border: str
    border_subtle: str
    text: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_text: str
    accent_soft: str
    good: str
    good_soft: str
    warn: str
    warn_soft: str
    bad: str
    bad_soft: str
    grid_line: str


DARK_PALETTE = ThemePalette(
    is_dark=True,
    bg="#131314",
    surface="#1E1F20",
    surface_alt="#17181A",
    surface_hover="#282A2C",
    border="#3C4043",
    border_subtle="#2D2E30",
    text="#E3E3E3",
    text_muted="#9AA0A6",
    accent="#8AB4F8",
    accent_hover="#A1C2FA",
    accent_text="#131314",
    accent_soft="#282A2C",
    good="#34D399",
    good_soft="#183229",
    warn="#FBBF24",
    warn_soft="#332A14",
    bad="#F28B82",
    bad_soft="#3B1D1C",
    grid_line="rgba(255, 255, 255, 0.06)",
)

LIGHT_PALETTE = ThemePalette(
    is_dark=False,
    bg="#F8F9FA",
    surface="#FFFFFF",
    surface_alt="#F1F3F4",
    surface_hover="#E8EAED",
    border="#DADCE0",
    border_subtle="#E8EAED",
    text="#1F1F1F",
    text_muted="#5F6368",
    accent="#1A73E8",
    accent_hover="#1765CC",
    accent_text="#FFFFFF",
    accent_soft="#E8F0FE",
    good="#137333",
    good_soft="#E6F4EA",
    warn="#B06000",
    warn_soft="#FEF7E0",
    bad="#C5221F",
    bad_soft="#FCE8E6",
    grid_line="rgba(0, 0, 0, 0.06)",
)


def get_palette(is_dark: bool) -> ThemePalette:
    return DARK_PALETTE if is_dark else LIGHT_PALETTE


def build_qss(p: ThemePalette) -> str:
    return f"""
QWidget {{
    font-family: "Segoe UI", "Inter", "DM Sans", -apple-system, sans-serif;
    font-size: 12px;
    color: {p.text};
}}
QMainWindow, QDialog {{
    background-color: {p.bg};
}}
QFrame#Card {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 14px;
}}
QFrame#SubCard {{
    background-color: {p.bg};
    border: 1px solid {p.border_subtle};
    border-radius: 10px;
}}
QFrame#TopBar {{
    background-color: {p.surface};
    border-bottom: 1px solid {p.border};
}}
QFrame#TransportDock {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    border-radius: 14px;
}}
QFrame#Divider {{
    background-color: {p.border_subtle};
    max-height: 1px;
    min-height: 1px;
}}
QFrame#DriftBanner {{
    background-color: {p.warn_soft};
    border-bottom: 1px solid {p.warn};
}}
QFrame#ErrorBanner {{
    background-color: {p.bad_soft};
    border-bottom: 1px solid {p.bad};
}}
QLabel#SectionTitle {{
    font-weight: 600;
    font-size: 12px;
    color: {p.text};
}}
QLabel#HeaderTitle {{
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.5px;
    color: {p.text};
}}
QLabel#Muted {{
    color: {p.text_muted};
    font-size: 11px;
}}
QLabel#Mono {{
    font-family: "Cascadia Mono", "JetBrains Mono", "Consolas", monospace;
    color: {p.text};
}}
QLabel#MonoMuted {{
    font-family: "Cascadia Mono", "JetBrains Mono", "Consolas", monospace;
    color: {p.text_muted};
    font-size: 11px;
}}
QPushButton {{
    background-color: {p.surface_alt};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 5px 10px;
    color: {p.text};
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {p.surface_hover};
}}
QPushButton:disabled {{
    opacity: 0.5;
    color: {p.text_muted};
}}
QPushButton#PrimaryBtn {{
    background-color: {p.accent};
    border: none;
    border-radius: 8px;
    padding: 6px 12px;
    color: {p.accent_text};
    font-weight: 600;
}}
QPushButton#PrimaryBtn:hover {{
    background-color: {p.accent_hover};
}}
QPushButton#GhostBtn {{
    background-color: transparent;
    border: none;
    border-radius: 7px;
    padding: 4px 8px;
    color: {p.text_muted};
    font-weight: 500;
}}
QPushButton#GhostBtn:hover {{
    background-color: {p.surface_hover};
    color: {p.text};
}}
QPushButton#SegBtn {{
    background-color: transparent;
    border: none;
    border-radius: 6px;
    padding: 4px 10px;
    color: {p.text_muted};
    font-size: 11px;
    font-weight: 500;
}}
QPushButton#SegBtn:checked {{
    background-color: {p.surface};
    color: {p.accent};
    font-weight: 600;
}}
QFrame#SegContainer {{
    background-color: {p.bg};
    border-radius: 8px;
    border: 1px solid {p.border_subtle};
}}
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit {{
    background-color: {p.bg};
    border: 1px solid {p.border};
    border-radius: 8px;
    padding: 4px 8px;
    color: {p.text};
}}
QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {{
    border-color: {p.accent};
}}
QComboBox::drop-down {{
    border: none;
    width: 18px;
}}
QComboBox QAbstractItemView {{
    background-color: {p.surface};
    border: 1px solid {p.border};
    selection-background-color: {p.accent_soft};
    selection-color: {p.accent};
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {p.border};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {p.accent};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: {p.accent};
    border: 2px solid {p.surface};
}}
QCheckBox {{
    color: {p.text_muted};
    font-size: 11px;
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 4px;
    border: 1px solid {p.border};
    background: {p.bg};
}}
QCheckBox::indicator:checked {{
    background: {p.accent};
    border-color: {p.accent};
}}
QScrollArea {{
    border: none;
    background-color: transparent;
}}
QScrollArea > QWidget > QWidget {{
    background-color: transparent;
}}
QScrollArea QWidget#ScrollContent {{
    background-color: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {p.border};
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QProgressBar {{
    background-color: {p.surface_hover};
    border: none;
    border-radius: 4px;
    text-align: center;
    color: transparent;
    height: 7px;
}}
QProgressBar::chunk {{
    border-radius: 4px;
    background-color: {p.accent};
}}
QListWidget {{
    background-color: {p.bg};
    border: 1px solid {p.border_subtle};
    border-radius: 8px;
    outline: none;
}}
"""
