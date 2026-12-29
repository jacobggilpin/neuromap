# Neuromap

**Real-time 3D EEG visualization, stateful DSP, signal-quality telemetry, and closed-loop Motor Imagery BCI workstation.**

Built with Python, PyQt5, MNE-Python, PyVista/PyVistaQt, scikit-learn, and NumPy/SciPy, with optional LabStreamingLayer (`pylsl`), BrainFlow (`brainflow`), and `mne-bids` backends.

---

## Architecture Overview

```text
src/neuromap/
├── config.py              # Canonical 64-ch 10-05 montage, colormaps (Voltage & ERD/ERS)
├── engine.py              # EEGDataLoader, SOS zero-phase DSP, full-rank FastICA, PlaybackEngine
├── decoder.py             # MotorImageryDecoder (CSP+LDA) & registry facade
├── decoders/
│   ├── base.py            # BaseBCIDecoder ABC, registry, calibration metrics, Wolpaw ITR
│   ├── fbcsp.py           # 9-band Filter Bank CSP + ANOVA selection + shrinkage LDA
│   └── riemannian.py      # Pure-NumPy/SciPy SPD Tangent Space + Euclidean Alignment
├── bci_worker.py          # Lock-protected EEGRingBuffer (stream_epoch) + QThread worker
├── signal_quality.py      # Vectorized SQI estimator (flatline/rail/60Hz/EMG/blink) + IDW repair
├── artifact_rejection.py  # Causal ASR (Mullen et al. 2015) + SpatialArtifactPipeline
├── qc_hud.py              # Live 64-ch mini-cap SQI HUD & p50/p95 decode latency readout
├── streaming/
│   ├── base.py            # EEGChunk, StreamMetrics, ChannelMapper, EEGStreamSource ABC
│   ├── causal_dsp.py      # Stateful CausalSOSFilter (exact zi continuity) & CausalFilterBank
│   ├── replay_source.py   # Paced PhysioNet/procedural replay with markers & dropout injection
│   ├── lsl_source.py      # Optional pylsl EEG + Marker inlet with clock-offset correction
│   └── brainflow_source.py# Optional BrainFlow hardware/synthetic board backend
├── source_imaging.py      # VTK-free sLORETA InverseKernelBuilder, μ/β ERD/ERS, Haufe patterns
├── bids_recorder.py       # Non-blocking EEG-BIDS writer (FIF/JSON/TSV + SHA-256 provenance)
├── viewports.py           # 2D IDW topomap (SQI rings) + 3D cortical viewport (Voltage/sLORETA/Pattern)
├── ui_components.py       # Waveforms, timeline minimap, sidebar, bipolar MI confidence gauge
├── workstation.py         # AnalysisPanelWidget (decoder switcher, stale-epoch gating, QC HUD)
└── benchmarks/
    └── eegmmidb_eval.py   # Reproducible PhysioNet EEGMMIDB multi-decoder leaderboard runner
```

---

## Setup

### Conda / Miniforge (recommended)
```bash
conda env create -f environment.yml
conda activate neuromap
```

### pip / venv (editable)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[3d,dev]"
# Optional hardware streaming & BIDS extras:
# pip install -e ".[bci,bids]"
```

---

## Usage

### Launch the GUI Workstation
```bash
python run_neuromap.py
```

### Train & Verify a Motor Imagery Decoder
```bash
# Default CSP+LDA on Subject 1 (runs 4, 8, 12)
python train_and_verify_bci.py

# Train FBCSP or Riemannian TS+EA with run-wise CV and 2.0 s window matching live inference
python train_and_verify_bci.py --decoder riemannian_ts --subject 1 --protocol runwise --window-sec 2.0
python train_and_verify_bci.py --decoder fbcsp --subject 1 --protocol runwise --window-sec 2.0
```

### Benchmark All Decoders on PhysioNet EEGMMIDB
```bash
python -m src.neuromap.decoder
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuromap.benchmarks.eegmmidb_eval \
    --subjects 1 2 3 4 5 6 7 8 9 10 --protocol runwise --window-sec 2.0
```

---

## Key Capabilities & Verified Benchmarks

### 1. Pluggable BCI Decoders (`feat/01-pluggable-riemannian-decoders`)
Unified `BaseBCIDecoder` registry supporting arbitrary channel counts, Rest abstention (`abstention_threshold`), module-path-independent `.joblib` artifacts (`_FORMAT_VERSION = 2`), and strict `stream_epoch` gating in `AnalysisPanelWidget`.

**10-Subject PhysioNet EEGMMIDB Baseline (CSP+LDA, 3.0 s epoch, 5-fold CV):**
- Mean ± Std CV Accuracy: **61.11 ± 18.44%** | Wolpaw ITR: **3.03 ± 5.46 bits/min** | Median Latency: **1.421 ± 0.250 ms**

**10-Subject PhysioNet EEGMMIDB Run-Wise Leaderboard (`LeaveOneGroupOut`, 2.0 s live-matched window):**

| Decoder | Acc (%) | Wolpaw ITR (bits/min) | Cohen's κ | Brier Score ↓ | Med Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `CSP+LDA` | 65.33 ± 14.31 | 4.37 ± 6.99 | 0.299 | 0.589 | **1.341** |
| `FBCSP (9-band)` | 59.33 ± 12.65 | 2.45 ± 5.70 | 0.172 | 0.793 | 8.146 |
| `Riemannian TS (no EA)` | **66.00 ± 14.97** | **4.60 ± 6.01** | **0.307** | **0.451** | 5.072 |
| `Riemannian TS + EA` | 63.56 ± 14.17 | 3.71 ± 5.80 | 0.259 | 0.453 | 5.586 |

*Aligning the training window (`2.0 s`) to the live ring buffer and using `LeaveOneGroupOut` raised CSP+LDA from 61.11% → 65.33% (+4.22 pts). `Riemannian TS` led on accuracy, ITR, κ, and calibration (Brier 0.451 vs. 0.589). 9-band FBCSP (36 features) slightly overfits at ~30 epochs/fold.*

### 2. Signal Quality HUD & Closed-Loop Causal ASR (`feat/04-signal-quality-asr-hud`)
- Vectorized per-channel SQI estimator detecting flatlines, rail saturation, 50/60 Hz hum, EMG ratios, and high-kurtosis blinks.
- Regularized IDW bad-channel repair + pure-NumPy/SciPy `CausalASR` + live FastICA `spatial_proj` parity routed into `BCIDecoderWorker`.
- Compact `SignalQualityHUDWidget` (64-ch mini-cap, SQI badge, artifact flags, p50/p95 decode latency) updated at 2.5 Hz.

### 3. Unified Streaming Spine & Stateful Causal DSP (`feat/02-streaming-spine-stateful-dsp`)
- Canonical `EEGChunk` / `EEGStreamSource` contract supporting `ReplayStreamSource`, optional `LSLStreamSource` (`pylsl`), and optional `BrainFlowStreamSource` (`brainflow`), plus `ChannelMapper` for 8–128 ch headsets and unit normalization to Volts.
- Truly stateful `CausalSOSFilter` carrying exact `zi` across arbitrary chunk boundaries (`< 1e-12` max error vs. single-pass `sosfilt`), `CausalFilterBank`, and polyphase resampling.

### 4. 3D Cortical Source Imaging & Haufe Patterns (`feat/03-cortical-source-imaging`)
- VTK-free `InverseKernelBuilder` precomputing an sLORETA-standardized minimum-norm kernel `K` (`< 15 mm` synthetic dipole recovery, `< 0.5 ms` projection per frame).
- Live μ (8–12 Hz) / β (13–30 Hz) ERD/ERS (%) & sensorimotor Laterality Index (`LI`) across left/right motor ROIs.
- Haufe et al. (2014) forward activation pattern transform $A = \Sigma_X W^\top \Sigma_S^{-1}$ exposing artifact leakage vs. sensorimotor cortex.
- Consolidated single-pass VTK rendering in `Brain3DWidget` + `BAD`/`WARN` SQI rings on `Topomap2DWidget`.

### 5. Asynchronous EEG-BIDS Recorder & Provenance (`feat/05-bids-recorder-provenance`)
- Non-blocking bounded-queue `BIDSSessionRecorder` writing lossless `.fif` recordings (fixing the prior 5,000-sample CSV truncation), `dataset_description.json`, `participants.tsv`, `*_eeg.json`, `*_channels.tsv` (with `good`/`bad` flags), `*_events.tsv`, `derivatives/neuromap/*_predictions.tsv`, and `provenance.json` (git SHA, library versions, SHA-256 hashes of EEG and decoder artifacts).

---

## Testing & Performance Profiling

```bash
# Run full headless pytest suite (62 passed, 0 warnings)
QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest -v

# Run 64-channel streaming latency & throughput benchmark (160/250/500 Hz)
QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tests/bench_performance.py
```

Verified streaming benchmark (`10 Hz` BCI hop, `2.0 s` window, `OPENBLAS_NUM_THREADS=1`):
- **160 Hz (320 samp):** p50/p95/p99 `1.39 / 1.83 / 2.04 ms` | `4.0%` CPU | `236.3 MB` RSS | `0/20` overruns
- **250 Hz (500 samp):** p50/p95/p99 `1.59 / 2.13 / 3.01 ms` | `4.5%` CPU | `228.6 MB` RSS | `0/20` overruns
- **500 Hz (1000 samp):** p50/p95/p99 `2.19 / 2.96 / 3.44 ms` | `4.5%` CPU | `268.9 MB` RSS | `0/20` overruns
