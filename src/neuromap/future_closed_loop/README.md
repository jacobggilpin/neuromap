# Future Closed-Loop BCI Subsystem (Planned Update)

The modules in this folder are preserved for a planned future update that adds **real-time closed-loop hardware streaming** (OpenBCI / Muse / LSL / BrainFlow) and live neurofeedback.

They are intentionally decoupled from the current open-loop imported-dataset workstation so the active codebase stays minimal and fast:

- `drift_guard.py`: Real-time session drift monitoring (`SQI < 70`, electrode RMS drift, μ/β non-stationarity) and adaptive neurofeedback scoring protocols (`Motor ERD`, `Alpha Relaxation`, `SMR Focus`).
- `ea_calibration.py`: Online cross-subject Euclidean Alignment (`R⁻¹/²` whitening) + 10-trial few-shot L2 ridge transfer head for adapting to a live headset wearer.
- `calibration_modal.py`: Guided 40-second 10-trial visual cue calibration dialog for live headset sessions.
