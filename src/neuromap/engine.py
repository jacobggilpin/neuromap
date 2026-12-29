"""
neuromap - Core Engine Architecture (Phase 4.03 + Real-Time BCI Ring Buffer Hook)
Targeted for 1920x1200 Display | High-DPI | Dark Modern Theme

Components:
- CentralizedChannelState: Single source of truth for channel multi-selection across all views.
- SharedInterpolationCache: Precomputed 128x128 2D regularized multiquadric IDW matrix & anti-aliased edge mask.
- EEGDataLoader: Dataset ingestion, MNE-Python / procedural EEG, zero-phase DSP filters,
  and dynamic FastICA artifact removal engine.
- PlaybackEngine: High-precision wall-clock ticker with optional EEGRingBuffer streaming hook.
"""

import os
import time
import math
from typing import Dict, List, Tuple, Optional, Set

import numpy as np
import scipy.signal

from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject

try:
    import mne
    from mne.datasets import eegbci
    MNE_AVAILABLE = True
except ImportError:
    MNE_AVAILABLE = False

from .config import (
    STANDARD_64_CHANNELS, PALETTE_COLORS, EVENT_COLOR_MAP,
    MONTAGE_2D_COORDS, StimulusEvent
)

# ==============================================================================
# CENTRALIZED CHANNEL STATE & CACHE MANAGERS
# ==============================================================================

class CentralizedChannelState(QObject):
    """
    Phase 4.02 Centralized Channel State:
    Single source of truth for channel activation across 2D Topomap, 3D Brain,
    Cascading Waveforms, and Header Badges.
    """
    selection_changed = pyqtSignal(set)

    def __init__(self, channel_names: List[str]):
        super().__init__()
        self.channel_names = list(channel_names)
        self.selected_channels: Set[str] = set()

    def toggle_channel(self, ch: str) -> bool:
        if ch in self.selected_channels:
            self.selected_channels.remove(ch)
            active = False
        else:
            self.selected_channels.add(ch)
            active = True
        self.selection_changed.emit(set(self.selected_channels))
        return active

    def select_all(self):
        self.selected_channels = set(self.channel_names)
        self.selection_changed.emit(set(self.selected_channels))

    def clear_all(self):
        self.selected_channels.clear()
        self.selection_changed.emit(set(self.selected_channels))

    def is_selected(self, ch: str) -> bool:
        return ch in self.selected_channels

    @property
    def count(self) -> int:
        return len(self.selected_channels)


class SharedInterpolationCache:
    """
    Phase 4.02 Shared Interpolation Matrix Cache:
    Precomputes high-resolution (128x128) 2D smooth regularized IDW matrix and
    anti-aliased circular alpha mask at application startup.
    Also caches 3D IDW matrix upon first computation.
    """
    def __init__(self, channel_names: List[str]):
        self.channel_names = channel_names
        self.grid_res_2d = 128

        # 1. High-Resolution 2D Grid
        x = np.linspace(-1.05, 1.05, self.grid_res_2d)
        y = np.linspace(-1.05, 1.05, self.grid_res_2d)
        self.grid_x, self.grid_y = np.meshgrid(x, y, indexing='ij')
        r_grid = np.sqrt(self.grid_x**2 + self.grid_y**2)

        # Anti-aliased smoothstep boundary mask
        self.alpha_mask_2d = np.clip((1.015 - r_grid) / 0.030, 0.0, 1.0)

        # 2. Extract Valid 2D Coordinates
        self.node_positions_2d = []
        self.valid_ch_names_2d = []
        for ch in self.channel_names:
            if ch in MONTAGE_2D_COORDS:
                self.node_positions_2d.append(MONTAGE_2D_COORDS[ch])
                self.valid_ch_names_2d.append(ch)

        coords_arr = np.array(self.node_positions_2d, dtype=np.float32)
        grid_pts = np.vstack([self.grid_x.ravel(), self.grid_y.ravel()]).T

        # 3. Regularized Multiquadric IDW Kernel (avoids bullseye artifacts)
        diff = grid_pts[:, np.newaxis, :] - coords_arr[np.newaxis, :, :]
        dist_sq = np.sum(diff**2, axis=-1)
        smoothing = 0.012
        weights = 1.0 / ((dist_sq + smoothing) ** 1.15)
        weights /= np.sum(weights, axis=1, keepdims=True)
        self.idw_2d_matrix = weights.astype(np.float32)

        # 3D Cache slots
        self.idw_3d_matrix: Optional[np.ndarray] = None
        self.elec_coords_3d: Dict[str, np.ndarray] = {}
        self.valid_ch_names_3d: List[str] = []


# ==============================================================================
# DATA LOADER & SIGNAL PROCESSING (WITH FASTICA ARTIFACT REMOVAL)
# ==============================================================================

class EEGDataLoader:
    """
    Loads MNE PhysioNet Motor Movement/Imagery dataset or generates high-fidelity
    synthetic 64-channel EEG with alpha rhythms and motor imagery desynchronization.
    Applies zero-phase Butterworth bandpass & notch filters.
    Includes FastICA spatial filtering engine for real-time artifact removal.
    """
    def __init__(self):
        self.sfreq: float = 160.0
        self.channel_names: List[str] = STANDARD_64_CHANNELS.copy()
        self.raw_data: Optional[np.ndarray] = None
        self.filtered_data: Optional[np.ndarray] = None
        self.base_filtered_data: Optional[np.ndarray] = None
        self.clean_data: Optional[np.ndarray] = None
        self.n_channels: int = 64
        self.n_samples: int = 0
        self.duration: float = 0.0
        self.events: List[StimulusEvent] = []
        self.channel_colors: Dict[str, str] = {}

        # FastICA Artifact Removal Attributes
        self.ica_enabled: bool = False
        self.ica_preset: str = "Ocular / Blinks (IC0)"
        self.ica_sources: Optional[np.ndarray] = None
        self.ica_mixing: Optional[np.ndarray] = None
        self.ica_unmixing: Optional[np.ndarray] = None
        self.ica_mean: Optional[np.ndarray] = None
        self.spatial_proj: Optional[np.ndarray] = None
        self.n_ica_components: int = 16

        for i, ch in enumerate(self.channel_names):
            self.channel_colors[ch] = PALETTE_COLORS[i % len(PALETTE_COLORS)]

        # Centralized State and Caches
        self.channel_state = CentralizedChannelState(self.channel_names)
        self.interpolation_cache = SharedInterpolationCache(self.channel_names)
        self.gfp_envelope: Optional[np.ndarray] = None

    def load_dataset(self) -> bool:
        if MNE_AVAILABLE:
            try:
                print("[INFO] Fetching PhysioNet Subject 1, Run 4...")
                raw_fnames = eegbci.load_data(1, [4], update_path=False)
                raw = mne.io.read_raw_edf(raw_fnames[0], preload=True, verbose=False)

                raw_chs = [ch.strip('.').upper() for ch in raw.ch_names]
                raw_upper_to_idx = {r_ch: idx for idx, r_ch in enumerate(raw_chs)}

                # Reorder strictly to STANDARD_64_CHANNELS; zero-fill any missing channel at its own index
                data_raw = raw.get_data()
                matched_count = 0
                ordered_data = np.zeros((len(STANDARD_64_CHANNELS), data_raw.shape[1]), dtype=np.float64)
                for std_idx, ch in enumerate(STANDARD_64_CHANNELS):
                    src_idx = raw_upper_to_idx.get(ch.upper())
                    if src_idx is not None:
                        ordered_data[std_idx, :] = data_raw[src_idx, :]
                        matched_count += 1

                if matched_count >= 60:
                    self.channel_names = STANDARD_64_CHANNELS.copy()
                    self.raw_data = ordered_data * 1e6  # µV for visualization
                    self.sfreq = float(raw.info['sfreq'])
                    self.n_channels, self.n_samples = self.raw_data.shape
                    self.duration = self.n_samples / self.sfreq

                    self.events.clear()
                    try:
                        events_arr, event_dict = mne.events_from_annotations(raw, verbose=False)
                        rev_dict = {v: k for k, v in event_dict.items()}
                        ann_durations = (
                            list(raw.annotations.duration)
                            if raw.annotations is not None and len(raw.annotations) > 0
                            else []
                        )
                        for idx_ev, ev in enumerate(events_arr):
                            sample = int(ev[0])
                            eid = rev_dict.get(ev[2], f"T{ev[2]}")
                            t_start = sample / self.sfreq
                            dur = float(ann_durations[idx_ev]) if idx_ev < len(ann_durations) and ann_durations[idx_ev] > 0 else 4.0
                            self.events.append(StimulusEvent(
                                event_id=eid,
                                label=EVENT_COLOR_MAP.get(eid, {}).get('name', eid),
                                start_time=t_start,
                                end_time=t_start + dur,
                                start_sample=sample,
                                end_sample=min(self.n_samples, sample + int(round(dur * self.sfreq)))
                            ))
                    except Exception:
                        self._generate_synthetic_events()

                    print(f"[SUCCESS] Loaded {self.n_channels} channels, {self.n_samples} samples ({self.duration:.1f}s @ {self.sfreq:.0f}Hz).")
                    self.apply_dsp_filters()
                    return True
            except Exception as e:
                print(f"[WARN] MNE loading failed ({e}). Falling back to procedural 64-channel EEG.")

        self._generate_procedural_eeg()
        self.apply_dsp_filters()
        return True

    def _generate_procedural_eeg(self):
        self.sfreq = 160.0
        self.duration = 125.0
        self.n_samples = int(self.sfreq * self.duration)
        self.n_channels = 64
        self.channel_names = STANDARD_64_CHANNELS.copy()

        rng = np.random.default_rng(42)
        t = np.linspace(0, self.duration, self.n_samples, endpoint=False)
        self.raw_data = np.zeros((self.n_channels, self.n_samples), dtype=np.float32)

        for i in range(self.n_channels):
            pink_noise = np.cumsum(rng.standard_normal(self.n_samples)) * 0.4
            pink_noise -= scipy.signal.savgol_filter(pink_noise, 501, 2)
            alpha_carrier = 14.0 * np.sin(2 * np.pi * 10.2 * t + (i * 0.18))
            beta_carrier = 5.0 * np.sin(2 * np.pi * 21.0 * t + (i * 0.35))
            theta_mod = 8.0 * np.sin(2 * np.pi * 6.0 * t)
            drift = 12.0 * np.sin(2 * np.pi * 0.3 * t)
            line_noise = 2.5 * np.sin(2 * np.pi * 60.0 * t)

            self.raw_data[i, :] = pink_noise + alpha_carrier + beta_carrier + theta_mod + drift + line_noise

        # Embed realistic ocular blink artifacts onto frontal channels (Fp1, Fpz, Fp2)
        blink_train = np.zeros(self.n_samples, dtype=np.float32)
        for b_time in np.arange(3.0, self.duration - 2.0, 6.5):
            b_idx = int(b_time * self.sfreq)
            dur_pts = int(0.35 * self.sfreq)
            if b_idx + dur_pts < self.n_samples:
                b_wave = np.hanning(dur_pts) * 75.0
                blink_train[b_idx:b_idx + dur_pts] += b_wave

        self.raw_data[0, :] += blink_train * 1.0   # Fp1
        self.raw_data[1, :] += blink_train * 1.15  # Fpz
        self.raw_data[2, :] += blink_train * 1.0   # Fp2

        # Embed lateral saccade artifacts onto F7 / F8
        for s_time in np.arange(5.0, self.duration - 3.0, 9.0):
            s_idx = int(s_time * self.sfreq)
            dur_pts = int(0.25 * self.sfreq)
            if s_idx + dur_pts < self.n_samples:
                s_wave = np.sin(np.linspace(0, np.pi, dur_pts)) * 35.0
                self.raw_data[8, s_idx:s_idx + dur_pts] += s_wave   # F7
                self.raw_data[16, s_idx:s_idx + dur_pts] -= s_wave  # F8

        self._generate_synthetic_events()
        print(f"[SUCCESS] Generated procedural EEG ({self.n_channels} channels, {self.n_samples} samples).")

    def _generate_synthetic_events(self):
        self.events.clear()
        cycle = [('T0', 4.0), ('T1', 4.0), ('T0', 4.0), ('T2', 4.0)]
        curr_t = 2.0
        idx = 0
        while curr_t < (self.duration - 4.0):
            eid, dur = cycle[idx % len(cycle)]
            s_samp = int(curr_t * self.sfreq)
            e_samp = int((curr_t + dur) * self.sfreq)
            self.events.append(StimulusEvent(
                event_id=eid,
                label=EVENT_COLOR_MAP[eid]['name'],
                start_time=curr_t,
                end_time=curr_t + dur,
                start_sample=s_samp,
                end_sample=e_samp
            ))
            curr_t += dur
            idx += 1

    def apply_dsp_filters(self, l_freq: float = 1.0, h_freq: float = 40.0, notch_freq: float = 60.0):
        if self.raw_data is None or self.raw_data.shape[1] == 0:
            raise ValueError("Cannot filter empty or unloaded EEG data.")
        nyq = 0.5 * self.sfreq
        if not (0.0 < l_freq < h_freq < nyq):
            raise ValueError(f"Bandpass cutoffs must satisfy 0 < l_freq < h_freq < {nyq:.2f} Hz.")
        if not (0.0 < notch_freq < nyq):
            raise ValueError(f"Notch frequency must satisfy 0 < notch_freq < {nyq:.2f} Hz.")

        print(f"[INFO] Filtering EEG: Bandpass [{l_freq}-{h_freq} Hz], Notch [{notch_freq} Hz]...")
        raw_f64 = np.asarray(self.raw_data, dtype=np.float64)
        if not np.all(np.isfinite(raw_f64)):
            raw_f64 = np.nan_to_num(raw_f64, nan=0.0, posinf=0.0, neginf=0.0)

        sos_band = scipy.signal.butter(3, [l_freq, h_freq], btype='bandpass', fs=self.sfreq, output='sos')
        b_notch, a_notch = scipy.signal.iirnotch(notch_freq / nyq, 30.0)

        if raw_f64.shape[1] > 27:
            s_bp = scipy.signal.sosfiltfilt(sos_band, raw_f64, axis=-1)
            self.filtered_data = scipy.signal.filtfilt(b_notch, a_notch, s_bp, axis=-1).astype(np.float32)
        else:
            s_bp = scipy.signal.sosfilt(sos_band, raw_f64, axis=-1)
            self.filtered_data = scipy.signal.lfilter(b_notch, a_notch, s_bp, axis=-1).astype(np.float32)

        self.base_filtered_data = self.filtered_data.copy()
        self._compute_gfp_envelope()

        # Decompose FastICA
        self.decompose_fastica()

    def decompose_fastica(self, n_components: int = 16):
        """
        Dynamic FastICA Spatial Filter Engine:
        Decomposes the 64-channel EEG array into statistically independent components
        using fixed-point iteration. Automatically ranks components:
        - IC0: Frontal vertical EOG / blinks (highest absolute frontal loading)
        - IC1: Lateral anterior saccades (highest horizontal differential |F7 - F8|)
        - IC2: Temporal high-frequency EMG muscle activity
        """
        data = self.base_filtered_data if self.base_filtered_data is not None else self.raw_data
        if data is None or data.shape[1] <= 1:
            return
        n_channels, n_samples = data.shape
        n_comp = min(int(n_components), n_channels, n_samples)
        if n_comp < 1:
            return

        print(f"[INFO] Running FastICA Spatial Decomposition ({n_comp} components)...")
        t0 = time.perf_counter()

        data_f64 = np.asarray(data, dtype=np.float64)
        mean_X = np.mean(data_f64, axis=1, keepdims=True)
        Xc = data_f64 - mean_X

        # Subsample if long for sub-second decomposition
        max_pts = min(n_samples, int(self.sfreq * 60))
        step = max(1, n_samples // max(1, max_pts))
        Xc_sub = Xc[:, ::step]
        n_sub = Xc_sub.shape[1]
        if n_sub <= 1:
            return

        # 1. PCA Whitening (guard rank-deficient / flatline eigenvalues)
        cov = np.dot(Xc_sub, Xc_sub.T) / (n_sub - 1)
        d, E = np.linalg.eigh(cov)
        idx = np.argsort(d)[::-1][:n_comp]
        d_sel = d[idx]
        d_max = float(np.max(d_sel)) if d_sel.size else 1.0
        d_floor = max(1e-6, d_max * 1e-8)
        d_safe = np.maximum(d_sel, d_floor)
        E = E[:, idx]

        K = np.dot(np.diag(1.0 / np.sqrt(d_safe)), E.T)
        Z = np.dot(K, Xc_sub)

        # 2. FastICA Fixed-Point Iteration (Hyvärinen 1999) in float64
        W = np.zeros((n_comp, n_comp), dtype=np.float64)
        rng = np.random.default_rng(42)
        for j in range(n_comp):
            w = rng.standard_normal(n_comp)
            w /= (np.linalg.norm(w) + 1e-12)
            for it in range(40):
                w_old = w.copy()
                u = np.dot(w, Z)
                tanh_u = np.tanh(u)
                w1 = np.mean(Z * tanh_u, axis=1) - np.mean(1.0 - tanh_u**2) * w
                if j > 0:
                    w1 -= np.dot(W[:j, :].T, np.dot(W[:j, :], w1))
                w1_norm = np.linalg.norm(w1)
                if w1_norm > 1e-10:
                    w = w1 / w1_norm
                if abs(abs(np.dot(w, w_old)) - 1.0) < 1e-3:
                    break
            W[j, :] = w

        W_unmix = np.dot(W, K)
        A_mix = np.linalg.pinv(W_unmix)
        S = np.dot(W_unmix, Xc)

        # 3. Automated Component Classification & Ranking (handles n_comp < 3 safely)
        order: List[int] = []
        frontal_scores = np.sum(np.abs(A_mix[:min(3, n_channels), :]), axis=0)
        ic0_idx = int(np.argmax(frontal_scores))
        order.append(ic0_idx)

        if n_comp >= 2 and n_channels > 16:
            lat_scores = np.abs(A_mix[8, :] - A_mix[16, :])
            for used in order:
                lat_scores[used] = -1.0
            order.append(int(np.argmax(lat_scores)))

        if n_comp >= 3 and n_channels > 36:
            temp_indices = [26, 34, 35, 36]
            temp_scores = np.sum(np.abs(A_mix[temp_indices, :]), axis=0)
            for used in order:
                temp_scores[used] = -1.0
            order.append(int(np.argmax(temp_scores)))

        order.extend(i for i in range(n_comp) if i not in order)
        self.ica_mixing = A_mix[:, order].astype(np.float32)
        self.ica_unmixing = W_unmix[order, :].astype(np.float32)
        self.ica_sources = S[order, :].astype(np.float32)
        self.ica_mean = mean_X.astype(np.float32)

        dt = (time.perf_counter() - t0) * 1000.0
        print(f"[SUCCESS] FastICA completed in {dt:.1f}ms. Ranked: IC0=Blink, IC1=Saccade, IC2=EMG.")

        self.apply_ica_rejection(self.ica_preset)

    def apply_ica_rejection(self, preset: str = "Ocular / Blinks (IC0)"):
        """
        Subtracts only the rejected artifact subspace from full-rank EEG so all
        non-artifact PCA dimensions remain intact:
        - 'Ocular / Blinks (IC0)': Removes IC0.
        - 'Ocular + Saccades (IC0, IC1)': Removes IC0 and IC1.
        - 'Aggressive EOG + EMG (IC0, IC1, IC2)': Removes IC0, IC1, IC2.
        """
        self.ica_preset = preset
        if self.ica_sources is None or self.ica_mixing is None or self.ica_unmixing is None:
            return

        if preset == "Ocular / Blinks (IC0)":
            reject_indices = [0]
        elif preset == "Ocular + Saccades (IC0, IC1)":
            reject_indices = [0, 1]
        elif preset == "Aggressive EOG + EMG (IC0, IC1, IC2)":
            reject_indices = [0, 1, 2]
        else:
            reject_indices = [0]

        valid_rej = [idx for idx in reject_indices if idx < self.ica_mixing.shape[1]]
        data = self.base_filtered_data if self.base_filtered_data is not None else self.raw_data
        if data is None:
            return

        if valid_rej:
            A_rej = self.ica_mixing[:, valid_rej]
            W_rej = self.ica_unmixing[valid_rej, :]
            self.spatial_proj = (np.eye(data.shape[0], dtype=np.float32) - np.dot(A_rej, W_rej)).astype(np.float32)
            Xc = data - self.ica_mean
            artifact = np.dot(A_rej, self.ica_sources[valid_rej, :])
            self.clean_data = (Xc - artifact + self.ica_mean).astype(np.float32)
        else:
            self.spatial_proj = np.eye(data.shape[0], dtype=np.float32)
            self.clean_data = data.copy()

        # Set active visualization buffer
        if self.ica_enabled:
            self.filtered_data = self.clean_data
        else:
            self.filtered_data = self.base_filtered_data

        self._compute_gfp_envelope()

    def _compute_gfp_envelope(self):
        """Computes Global Field Power (GFP) envelope for mini-map timeline navigation."""
        if self.filtered_data is None or self.n_samples <= 0:
            self.gfp_envelope = None
            return
        mean_v = np.mean(self.filtered_data, axis=0)
        gfp = np.sqrt(np.mean((self.filtered_data - mean_v)**2, axis=0))
        target_pts = 1200
        step = max(1, self.n_samples // target_pts)
        gfp_sub = gfp[::step][:target_pts]
        if gfp_sub.size == 0:
            self.gfp_envelope = None
            return
        denom = (np.max(gfp_sub) - np.min(gfp_sub)) + 1e-6
        self.gfp_envelope = ((gfp_sub - np.min(gfp_sub)) / denom) * 0.7 - 0.35


# ==============================================================================
# PLAYBACK ENGINE (HIGH PRECISION TICKER + BCI RING BUFFER HOOK)
# ==============================================================================

class PlaybackEngine(QObject):
    frame_changed = pyqtSignal(int, float)
    state_changed = pyqtSignal(bool)
    buffer_reset = pyqtSignal()

    def __init__(self, data_loader: EEGDataLoader):
        super().__init__()
        self.data_loader = data_loader
        self.is_playing = False
        self.playback_speed = 1.0
        self.current_sample = 0
        self.ring_buffer = None  # Attached by AnalysisPanelWidget (EEGRingBuffer)

        self.timer = QTimer(self)
        self.timer.setInterval(30)  # ~33 FPS wall-clock ticker
        self.timer.timeout.connect(self._on_tick)

        self._last_tick_time = time.perf_counter()
        self._sample_accum = 0.0

    def play(self):
        if not self.is_playing:
            self.is_playing = True
            self._last_tick_time = time.perf_counter()
            self._sample_accum = 0.0
            self.timer.start()
            self.state_changed.emit(True)

    def pause(self):
        if self.is_playing:
            self.is_playing = False
            self.timer.stop()
            self.state_changed.emit(False)

    def toggle_play(self):
        if self.is_playing:
            self.pause()
        else:
            self.play()

    def set_speed(self, speed: float):
        self.playback_speed = max(0.05, min(1.0, float(speed)))

    def clear_stream_buffer(self):
        """Clear attached BCI ring buffer and notify downstream display listeners."""
        if self.ring_buffer is not None:
            self.ring_buffer.clear()
        self.buffer_reset.emit()

    def seek_sample(self, sample_idx: int):
        if self.data_loader.n_samples <= 0:
            self.current_sample = 0
            self._sample_accum = 0.0
            self.clear_stream_buffer()
            self.frame_changed.emit(0, 0.0)
            return
        self.current_sample = max(0, min(self.data_loader.n_samples - 1, int(sample_idx)))
        self._sample_accum = 0.0
        self.clear_stream_buffer()
        t_sec = self.current_sample / self.data_loader.sfreq
        self.frame_changed.emit(self.current_sample, t_sec)

    def seek_time(self, t_sec: float):
        self.seek_sample(int(t_sec * self.data_loader.sfreq))

    def step_forward(self, seconds: float = 1.0):
        self.seek_sample(self.current_sample + int(seconds * self.data_loader.sfreq))

    def step_backward(self, seconds: float = 1.0):
        self.seek_sample(self.current_sample - int(seconds * self.data_loader.sfreq))

    def step_frame_forward(self, delta_samples: int = 1):
        """Frame-by-Frame forward step (1 sample = 6.25ms at 160Hz)."""
        if self.is_playing:
            self.pause()
        self.seek_sample(self.current_sample + delta_samples)

    def step_frame_backward(self, delta_samples: int = 1):
        """Frame-by-Frame backward step (1 sample = 6.25ms at 160Hz)."""
        if self.is_playing:
            self.pause()
        self.seek_sample(self.current_sample - delta_samples)

    def _on_tick(self):
        if self.data_loader.n_samples <= 0:
            return
        now = time.perf_counter()
        dt = max(0.0, now - self._last_tick_time)
        self._last_tick_time = now

        prev_sample = self.current_sample
        self._sample_accum += dt * self.data_loader.sfreq * self.playback_speed
        step = int(self._sample_accum)
        self._sample_accum -= step
        if step == 0:
            return
        self.current_sample += step

        if self.current_sample >= self.data_loader.n_samples:
            self.current_sample = 0
            self.clear_stream_buffer()
        elif self.ring_buffer is not None and self.data_loader.raw_data is not None:
            if self.current_sample > prev_sample:
                # Stream causal raw EEG converted from µV -> Volts to match decoder training scale.
                chunk = np.asarray(
                    self.data_loader.raw_data[:, prev_sample:self.current_sample],
                    dtype=np.float64,
                ) * 1e-6
                if not np.all(np.isfinite(chunk)):
                    chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0)
                self.ring_buffer.push(chunk)

        t_sec = self.current_sample / self.data_loader.sfreq
        self.frame_changed.emit(self.current_sample, t_sec)