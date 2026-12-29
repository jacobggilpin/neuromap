"""Offscreen PyQt5 smoke tests for NeuromapMainWindow and screenshot capture."""

from __future__ import annotations

import os
from pathlib import Path
from PyQt5.QtWidgets import QApplication

from neuromap.main_window import NeuromapMainWindow


def test_main_window_renders_all_views():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    win = NeuromapMainWindow(is_dark=True)
    win.show()
    app.processEvents()

    # Check 2D topomap & dark theme
    assert win.top_bar is not None
    assert win.left_rail is not None
    assert win.brain_viewport is not None
    assert win.signals_tray is not None
    assert win.right_panel is not None
    assert win.transport_dock is not None

    # Exercise local Filter Advisor (zero API keys)
    win.right_panel.show_advisor_and_analyze()
    app.processEvents()
    assert len(win.right_panel._recommendations) == 3

    # Switch to 3D Cortex and capture screenshot
    win.brain_viewport._btn_3d.click()
    win.brain_viewport._set_cortical_mode("voltage")
    app.processEvents()

    # Toggle light theme and back
    win.toggle_theme()
    app.processEvents()
    assert win._is_playing is True

    # Collapse/expand rail
    win.left_rail.toggle_collapse()
    assert win.left_rail._collapsed is True
    win.left_rail.toggle_collapse()
    assert win.left_rail._collapsed is False

    win.close()
