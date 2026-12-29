"""Offscreen PyQt5 smoke tests for the streamlined Neuromap workstation."""

from __future__ import annotations

import os
from PyQt5.QtWidgets import QApplication

from neuromap.main_window import NeuromapMainWindow


def test_streamlined_workstation_and_auto_tune_ai():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    win = NeuromapMainWindow(is_dark=True)
    win.show()
    app.processEvents()

    # Verify Auto-Tune AI Filter inside Signal Controls suggests AND auto-applies immediately
    old_cfg = win._recording.filter_config
    win._run_auto_tune_ai("Motor Imagery (mu/beta ERD 8–30 Hz)")
    app.processEvents()
    assert win._last_ai_rec is not None
    assert win._recording.filter_config.low_hz == win._last_ai_rec.low_hz
    assert win._recording.filter_config.high_hz == win._last_ai_rec.high_hz
    assert win.left_rail._ai_card.isVisible() is True
    assert old_cfg != win._recording.filter_config

    # Verify open-ended decoder output
    assert win._prediction is not None
    assert len(win._prediction.hypotheses) == 8

    # Switch to 3D Cortex and toggle Light mode
    win.brain_viewport._btn_3d.click()
    win.toggle_theme()
    app.processEvents()

    # Collapse/expand rail
    win.left_rail.toggle_collapse()
    assert win.left_rail._collapsed is True
    win.left_rail.toggle_collapse()
    assert win.left_rail._collapsed is False

    win.close()
