"""BrainViewport container switching between 2D Scalp Map and 3D Cortex."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..decoder import PredictionResult
from ..engine import EEGRecording
from .brain_3d import Brain3DWidget
from .topomap_2d import Topomap2DWidget


class BrainViewport(QFrame):
    channel_toggled = pyqtSignal(str)
    select_all_requested = pyqtSignal()
    clear_selection_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self._view_mode = "2d"
        self._cortical_mode = "voltage"
        self._show_heatmap = True
        self._show_electrodes = True

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Header
        hdr = QWidget()
        h_lay = QHBoxLayout(hdr)
        h_lay.setContentsMargins(12, 8, 12, 8)
        h_lay.setSpacing(10)

        seg = QFrame()
        seg.setObjectName("SegContainer")
        s_lay = QHBoxLayout(seg)
        s_lay.setContentsMargins(3, 3, 3, 3)
        s_lay.setSpacing(2)
        self._btn_2d = QPushButton("2D Scalp Map")
        self._btn_2d.setObjectName("SegBtn")
        self._btn_2d.setCheckable(True)
        self._btn_2d.setChecked(True)
        self._btn_3d = QPushButton("3D Cortex")
        self._btn_3d.setObjectName("SegBtn")
        self._btn_3d.setCheckable(True)
        grp = QButtonGroup(self)
        grp.addButton(self._btn_2d)
        grp.addButton(self._btn_3d)
        self._btn_2d.clicked.connect(lambda: self._set_mode("2d"))
        self._btn_3d.clicked.connect(lambda: self._set_mode("3d"))
        s_lay.addWidget(self._btn_2d)
        s_lay.addWidget(self._btn_3d)
        h_lay.addWidget(seg)

        self._count_lbl = QLabel("5 / 64 active")
        self._count_lbl.setObjectName("MonoMuted")
        h_lay.addWidget(self._count_lbl)

        h_lay.addStretch(1)

        sel_all_btn = QPushButton("Select All")
        sel_all_btn.setObjectName("GhostBtn")
        sel_all_btn.clicked.connect(self.select_all_requested.emit)
        clr_btn = QPushButton("Clear")
        clr_btn.setObjectName("GhostBtn")
        clr_btn.clicked.connect(self.clear_selection_requested.emit)
        h_lay.addWidget(sel_all_btn)
        h_lay.addWidget(clr_btn)
        lay.addWidget(hdr)

        # Dedicated 3D mode toolbar (visible only in 3D view so controls never clip)
        self._mode3d_bar = QFrame()
        self._mode3d_bar.setObjectName("SubCard")
        m3_lay = QHBoxLayout(self._mode3d_bar)
        m3_lay.setContentsMargins(10, 5, 10, 5)
        m3_lay.setSpacing(10)
        m_seg = QFrame()
        m_seg.setObjectName("SegContainer")
        ms_lay = QHBoxLayout(m_seg)
        ms_lay.setContentsMargins(2, 2, 2, 2)
        ms_lay.setSpacing(2)
        m_grp = QButtonGroup(self)
        for mid, label in [("voltage", "Voltage"), ("sloreta", "sLORETA"), ("pattern", "Pattern")]:
            b = QPushButton(label)
            b.setObjectName("SegBtn")
            b.setCheckable(True)
            b.setChecked(mid == "voltage")
            b.setMinimumWidth(62)
            b.clicked.connect(lambda _c, mode=mid: self._set_cortical_mode(mode))
            m_grp.addButton(b)
            ms_lay.addWidget(b)
        m3_lay.addWidget(m_seg)

        self._chk_heat = QCheckBox("Heatmap")
        self._chk_heat.setChecked(True)
        self._chk_heat.toggled.connect(self._toggle_heatmap)
        m3_lay.addWidget(self._chk_heat)

        self._chk_elec = QCheckBox("Electrodes")
        self._chk_elec.setChecked(True)
        self._chk_elec.toggled.connect(self._toggle_electrodes)
        m3_lay.addWidget(self._chk_elec)

        m3_lay.addStretch(1)

        reset_btn = QPushButton("Reset Top-Down")
        reset_btn.setObjectName("GhostBtn")
        reset_btn.clicked.connect(lambda: self.brain_3d.reset_top_down())
        m3_lay.addWidget(reset_btn)
        self._mode3d_bar.setVisible(False)
        lay.addWidget(self._mode3d_bar)

        div = QFrame()
        div.setObjectName("Divider")
        lay.addWidget(div)

        self._stack = QStackedWidget()
        self.topomap_2d = Topomap2DWidget()
        self.brain_3d = Brain3DWidget()
        self.topomap_2d.channel_toggled.connect(self.channel_toggled.emit)
        self.brain_3d.channel_toggled.connect(self.channel_toggled.emit)
        self._stack.addWidget(self.topomap_2d)
        self._stack.addWidget(self.brain_3d)
        lay.addWidget(self._stack, 1)

    def _set_mode(self, mode: str) -> None:
        self._view_mode = mode
        self._stack.setCurrentIndex(0 if mode == "2d" else 1)
        self._mode3d_bar.setVisible(mode == "3d")

    def _set_cortical_mode(self, mode: str) -> None:
        self._cortical_mode = mode
        self.brain_3d._cortical_mode = mode
        self.brain_3d.update()

    def _toggle_heatmap(self, val: bool) -> None:
        self._show_heatmap = val
        self.brain_3d._show_heatmap = val
        self.brain_3d.update()

    def _toggle_electrodes(self, val: bool) -> None:
        self._show_electrodes = val
        self.brain_3d._show_electrodes = val
        self.brain_3d.update()

    def update_state(
        self,
        recording: EEGRecording,
        voltages_uv: np.ndarray,
        prediction: PredictionResult | None,
        selected_channels: list[str],
        vmax_uv: float,
        sqi_status_map: dict[str, str],
        is_dark: bool,
    ) -> None:
        self._count_lbl.setText(f"{len(selected_channels)} / {recording.n_channels} active")
        self.topomap_2d.update_state(recording, voltages_uv, selected_channels, vmax_uv, sqi_status_map, is_dark)
        self.brain_3d.update_state(
            recording,
            voltages_uv,
            prediction,
            selected_channels,
            vmax_uv,
            sqi_status_map,
            self._cortical_mode,
            self._show_heatmap,
            self._show_electrodes,
            is_dark,
        )
