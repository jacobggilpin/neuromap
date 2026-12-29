# Neuromap — Local Python Desktop EEG & BCI Workstation

A **100% local, zero-API-key** Python desktop application for real-time EEG visualization, zero-phase DSP filtering, FastICA artifact cleaning, Signal Quality (SQI) monitoring, cross-subject Euclidean Alignment (EA) calibration, adaptive neurofeedback, and closed-loop motor imagery decoding.

No Node.js, no cloud servers, no API keys, and no Ollama/WebSocket bridge required.

---

## Quick Start (Windows / macOS / Linux)

```bash
# 1. Create and activate a virtual environment (optional, recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install lightweight local dependencies
pip install -r requirements.txt

# 3. Launch the desktop workstation
python run_neuromap.py
```

---

## Features

- **2D Scalp Topomap**: High-DPI 128×128 IDW interpolated voltage map with unified coolwarm diverging colormap, nose/ears montage, click-to-toggle electrodes, hover µV readout, and `GOOD`/`WARN`/`BAD` SQI status rings.
- **Interactive 3D Cortex**: Pure-QPainter dual-hemisphere gyri-shaded 3D brain viewport (no fragile VTK/OpenGL dependency) with drag-to-orbit, scroll-to-zoom, Top-Down reset, and `Voltage` / `sLORETA` / `Haufe Pattern` modes.
- **Multi-Channel Waveforms & PSD**: Real-time scrolling traces with optional unfiltered A/B ghost overlay, Hann-windowed FFT power spectral density, canonical EEG band shading (`δ`, `θ`, `μ/α`, `β`, `γ`), and theoretical filter transfer preview overlay.
- **Zero-Phase DSP & FastICA**: Butterworth HPF/LPF/Notch filtering (`sosfiltfilt`), spatial subspace artifact cleaning (`IC0` blinks, `IC1` saccades, `IC2` temporal EMG), and artifact-gated BCI decoding.
- **Local BCI Decoders & EA Calibration**: Switch between `UniversalBrain Local Proxy`, `Riemannian TS + EA`, `CSP + Shrinkage LDA`, and `FBCSP (9-Band)`. Includes an instant Open-Loop or 40-second guided 10-trial **Euclidean Alignment (`R⁻¹/²`) + few-shot L2 ridge** calibration modal with Leave-One-Trial-Out (LOO) accuracy.
- **Neurofeedback & Session Drift Guard**: Live `Motor ERD`, `Alpha Relaxation`, and `SMR Focus` protocols, threshold slider, target streak timer, SQI/drift sparkline, low-SQI alert banner, and optional auto-refit FastICA.
- **Local Filter Advisor (No API Key)**: Analyzes live PSD band powers, line hum, EMG ratio, and blink kurtosis locally to produce 3 ranked DSP + FastICA recommendations with `Preview on PSD` and one-click `Apply`.
- **EDF / EDF+ / CSV Import & Session Export**: Open or drag-and-drop `.edf`, `.edf+`, `.bdf`, or `.csv` files directly into the workstation, and export filtered CSV or BIDS metadata JSON.
- **Material 3 Dark & Light Themes** + keyboard shortcuts (`Space` Play/Pause, `F4` Collapse Left Rail, `←`/`→` Step ±0.1 s).

---

## Project Structure

```text
run_neuromap.py                  # One-command desktop launcher
requirements.txt                 # numpy, scipy, PyQt5
pyproject.toml                   # Python package metadata & pytest config
src/neuromap/
├── config.py                    # 64-ch 10-05 montage, ROIs, palettes, LUT, ICA presets
├── dsp.py                       # Zero-phase biquad Butterworth filters, |H(f)|⁴ gain, FFT PSD
├── parsers.py                   # Binary EDF/EDF+ & CSV parsers + fallback cue events
├── signal_quality.py            # Vectorized SQI (0–100) + IDW bad-channel repair
├── ea_calibration.py            # Euclidean Alignment (R⁻¹/²) + 10-trial ridge head + LOO CV
├── engine.py                    # EEGRecording, PhysioNet S001 sim, IDW cache, FastICA, export
├── decoder.py                   # 4 local BCI decoders + artifact gating + Haufe pattern
├── drift_guard.py               # Neurofeedback protocols + SQI/drift baseline monitor
├── filter_advisor.py            # 100% local zero-API-key DSP Filter Advisor
├── theme.py                     # Material 3 Dark & Light QSS stylesheets
├── main_window.py               # Main PyQt5 Workstation Window
└── widgets/
    ├── top_bar.py               # Brand bar, Open EEG File, Light/Dark toggle
    ├── left_control_rail.py     # Acquisition mode, scaling, filters, FastICA, export
    ├── brain_viewport.py        # 2D Scalp Map / 3D Cortex container
    ├── topomap_2d.py            # QPainter 2D IDW scalp heatmap
    ├── brain_3d.py              # QPainter interactive 3D cortical hemispheres
    ├── signals_tray.py          # Waveforms & PSD spectrum + filter preview
    ├── transport_dock.py        # Play/Pause, step, speed, GFP event scrubber
    ├── right_panel.py           # Decoder | Drift & NF | Filter Advisor tabs
    └── calibration_modal.py     # Instant & 40s guided EA calibration modal
tests/
├── test_core_pipeline.py        # Unit tests for DSP, parsers, SQI, decoder, EA, drift, advisor
└── test_gui_offscreen.py        # Headless PyQt5 smoke tests & screenshot verification
```

---

## Running Tests

```bash
pip install -e ".[dev]"
QT_QPA_PLATFORM=offscreen pytest -v
```
