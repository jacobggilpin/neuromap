"""Tests for Upgrade #2: Stateful CausalSOSFilter, FilterBank, ChannelMapper, and streaming backends."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import sosfilt

from neuromap.engine import EEGDataLoader
from neuromap.streaming import (
    BrainFlowStreamSource,
    CausalFilterBank,
    CausalSOSFilter,
    ChannelMapper,
    LSLStreamSource,
    ReplayStreamSource,
    is_brainflow_available,
    is_pylsl_available,
    resample_chunk,
)


def test_causal_sos_filter_bit_exact_chunk_equivalence():
    rng = np.random.default_rng(7)
    data = rng.standard_normal((16, 1000)) * 1e-5

    flt_full = CausalSOSFilter(n_channels=16, sfreq=160.0, l_freq=8.0, h_freq=30.0, notch_freq=60.0)
    ref = flt_full.process(data)

    # Compare against arbitrary irregular chunk sizes
    flt_chunk = CausalSOSFilter(n_channels=16, sfreq=160.0, l_freq=8.0, h_freq=30.0, notch_freq=60.0)
    chunks = np.split(data, [1, 17, 50, 123, 333, 600, 999], axis=1)
    out = np.concatenate([flt_chunk.process(c) for c in chunks], axis=1)

    max_err = float(np.max(np.abs(out - ref)))
    assert max_err < 1e-12

    # Reset restores exact initial response
    flt_chunk.reset()
    out2 = flt_chunk.process(data)
    assert np.allclose(out2, ref, atol=1e-12)

    # Verify against raw scipy sosfilt
    raw_ref = sosfilt(flt_full.sos, data, axis=-1)
    assert np.allclose(ref, raw_ref, atol=1e-12)


def test_causal_sos_notch_attenuates_60hz():
    sfreq = 250.0
    t = np.arange(1000) / sfreq
    tone_60 = np.tile(np.sin(2.0 * np.pi * 60.0 * t), (4, 1))
    flt = CausalSOSFilter(n_channels=4, sfreq=sfreq, l_freq=None, h_freq=None, notch_freq=60.0)
    out = flt.process(tone_60)
    # After transient settles, 60 Hz should drop > 20 dB
    att_db = 20.0 * np.log10((np.std(tone_60[:, 500:]) + 1e-12) / (np.std(out[:, 500:]) + 1e-12))
    assert att_db > 20.0


def test_causal_filterbank_and_resampling():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 320))
    fb = CausalFilterBank(n_channels=8, sfreq=160.0, bands=[(4, 8), (8, 12), (13, 30)])
    y = fb.process(x)
    assert y.shape == (3, 8, 320)
    fb.reset()

    res = resample_chunk(x, src_sfreq=160.0, dst_sfreq=250.0)
    assert res.shape == (8, 500)


def test_channel_mapper_reorders_and_scales_units():
    src_ch = ["c4.", "c3.", "cz."]
    dst_ch = ["C3", "Cz", "C4", "Fz"]
    mapper = ChannelMapper(src_ch, target_channels=dst_ch, input_unit="uv")
    raw = np.array([[4.0, 4.0], [3.0, 3.0], [0.5, 0.5]])
    mapped = mapper.map_chunk(raw)
    assert mapped.shape == (4, 2)
    assert np.allclose(mapped[0], 3e-6)  # C3
    assert np.allclose(mapped[1], 0.5e-6)  # Cz
    assert np.allclose(mapped[2], 4e-6)  # C4
    assert np.allclose(mapped[3], 0.0)  # missing Fz
    assert mapper.missing_channels == ["Fz"]


def test_replay_stream_source_markers_seek_and_dropouts():
    loader = EEGDataLoader()
    loader._generate_procedural_eeg()
    src = ReplayStreamSource(loader, speed=1.0, dropout_prob=0.0, seed=42)
    src.connect()
    chunk = src.pull_chunk(max_samples=640)  # 4.0 s at 160 Hz (covers first T0 event at t=2.0)
    assert chunk is not None
    assert chunk.samples_v.shape == (64, 640)
    assert np.max(np.abs(chunk.samples_v)) < 1e-2  # Volts, not µV
    assert any(code == "T0" for _, code in chunk.markers)

    prev_epoch = chunk.stream_epoch
    src.seek(0)
    chunk2 = src.pull_chunk(max_samples=160)
    assert chunk2 is not None and chunk2.stream_epoch == prev_epoch + 1
    assert src.metrics().samples_received == 800
    src.disconnect()

    # Dropout injection test
    drop_src = ReplayStreamSource(loader, dropout_prob=1.0, seed=1)
    drop_src.connect()
    assert drop_src.pull_chunk(max_samples=64) is None
    assert drop_src.metrics().packets_dropped == 1


def test_optional_hardware_backends_graceful_lazy_import():
    if not is_pylsl_available():
        with pytest.raises(ImportError, match="pylsl"):
            LSLStreamSource().connect()
    if not is_brainflow_available():
        with pytest.raises(ImportError, match="brainflow"):
            BrainFlowStreamSource().connect()
