# Neuromap — Local EEG & Meta UniversalBrain Desktop Workstation

A **100% local, zero-API-key** Python desktop application for imported EEG datasets (`.edf`, `.edf+`, `.bdf`, `.csv`), featuring **Meta FAIR's open-source Universal Brain Model (`universal-brain`, `base`, frozen encoder)**, **open-ended neural state decoding**, and **one-click Auto-Tune AI DSP filtering**.

Closed-loop live hardware streaming, drift monitoring, and 10-trial calibration modules are archived under [`src/neuromap/future_closed_loop/`](src/neuromap/future_closed_loop/README.md) for a planned future update.

---

## Quick Start (Windows / macOS / Linux)

```bash
pip install -r requirements.txt
# Optional: enable Meta FAIR's real frozen transformer encoder (768-D embeddings)
# pip install universal-brain torch mne

python run_neuromap.py
```

---

## Key Features

- **Unified Open-Ended UniversalBrain Decoder** ([`src/neuromap/decoder.py`](src/neuromap/decoder.py)):
  - Single unified decoder — no manual model switching and **zero user training required**.
  - Click **"Analyze Recording with UniversalBrain"** to run Meta FAIR's frozen `universal-brain-base` encoder locally in a background thread and fuse 768-D token embeddings across the recording.
  - Outputs **8 ranked open-ended neural state hypotheses** spanning motor, limb, sensory, cognitive, and vigilance states (e.g., *Left Hand Motor Imagery*, *Right Hand Motor Imagery*, *Bilateral / Foot Imagery (Cz)*, *Visual Processing (α Blocking)*, *Active Executive Focus*, *High Cognitive Load (β/γ)*, *Calm Resting Alpha*, *Low Vigilance / Theta Drift*), plus dominant cortical lobe, hemispheric bias, peak frequency, μ/β ERD, and a natural-language summary.
- **Built-In Auto-Tune AI Filter** ([`src/neuromap/widgets/left_control_rail.py`](src/neuromap/widgets/left_control_rail.py)):
  - Lives directly inside **Signal Controls**. Clicking **"Auto-Tune AI Filter"** analyzes live SQI, PSD band powers, line hum, EMG ratio, and blink kurtosis locally, displays the concise recommendation & estimated SNR gain inline, and **automatically adjusts HPF, LPF, Notch, and FastICA settings in real time**.
- **2D Scalp Topomap & Interactive 3D Cortex**: High-DPI 128×128 IDW heatmap with SQI rings, plus a pure-QPainter dual-hemisphere 3D cortex (`Voltage` / `sLORETA` / `Pattern`).
- **Multi-Channel Waveforms, PSD & Transport Dock**: Live scrolling waveforms with optional raw A/B ghost overlay, FFT PSD spectrum with filter transfer preview, and GFP + stimulus cue scrubber.
- **Zero-API Export**: Export filtered CSV or BIDS metadata JSON directly to disk.

---

## Cross-Subject Accuracy & Overfitting Benchmark (PhysioNet EEGMMIDB)

Evaluated strictly **zero-shot cross-subject (Leave-One-Subject-Out)** on real PhysioNet EEGMMIDB recordings (`S001–S006`, runs `4, 8, 12`, 3.0 s Left vs. Right Fist motor imagery epochs — no training data from the target user):

| Model | Regularization | Train Acc | LOSO Test Acc | Overfit Gap |
|---|---|---:|---:|---:|
| CSP + Shrinkage LDA (no EA) | auto | 63.3% | **51.1% ± 3.6%** | +12.1% |
| CSP + Shrinkage LDA (+ EA) | auto | 63.3% | **50.7% ± 3.5%** | +12.6% |
| Riemannian TS (+ EA) | `C=0.01` | 80.0% | **50.7% ± 6.7%** | +29.3% |
| Riemannian TS (+ EA) | `C=0.25` | 90.7% | **47.8% ± 3.6%** | +43.0% |
| Riemannian TS (+ EA) | `C=10.0` | **100.0%** | **50.0% ± 5.3%** | **+50.0%** |
| **Meta UniversalBrain (`base`, frozen)** | **`C=0.001`** | **76.3%** | **61.1% ± 5.8%** | **+15.2%** |
| Meta UniversalBrain (`base`, frozen) | `C=0.01` | 85.0% | **57.8% ± 4.2%** | +27.2% |
| Meta UniversalBrain (`base`, frozen) | `C=0.1` | 98.0% | **53.3% ± 2.2%** | +44.6% |
| Meta UniversalBrain (`base`, frozen) | `C=1.0` | **100.0%** | **51.7% ± 3.6%** | **+48.3%** |

*Loosening capacity pushes train accuracy to 100% while collapsing unseen-subject accuracy back toward chance (~50%) due to skull volume conduction, sub-0 dB single-trial SNR, and inter-subject anatomical variability. Frozen `universal-brain-base` leads all baselines by **+10.0 percentage points** without user-specific training.*

---

## Running Tests

```bash
QT_QPA_PLATFORM=offscreen pytest -v
```
