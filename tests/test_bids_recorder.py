"""Tests for Upgrade #5: Async EEG-BIDS session recorder and SHA-256 provenance manifest."""

from __future__ import annotations

import csv
import json

import mne
import numpy as np

from neuromap.bids_recorder import BIDSSessionRecorder, export_full_session_bids
from neuromap.config import STANDARD_64_CHANNELS
from neuromap.engine import EEGDataLoader


def test_bids_full_120s_roundtrip_and_provenance(tmp_path):
    sfreq = 160.0
    n_samples = 120 * 160  # 19,200 samples (> 5,000 old CSV limit!)
    rng = np.random.default_rng(7)
    data = rng.standard_normal((64, n_samples), dtype=np.float64) * 1e-5

    fake_model = tmp_path / "dummy.joblib"
    fake_model.write_bytes(b"neuromap-model-bytes")

    bids_root = tmp_path / "bids_out"
    rec = BIDSSessionRecorder(
        output_root=bids_root,
        subject="01",
        session="01",
        task="motorimagery",
        sfreq=sfreq,
        channel_names=STANDARD_64_CHANNELS,
        bad_channels=["Fp1"],
        model_path=fake_model,
    )
    rec.start()
    for start in range(0, n_samples, 320):
        assert rec.push_eeg(data[:, start : start + 320])
    for i in range(30):
        assert rec.push_event(i * 4.0, 3.0, "T1" if i % 2 == 0 else "T2", "imagery")
    for i in range(100):
        assert rec.push_prediction(i * 0.1, "Left Fist", 0.85, 1.5, abstained=False, stream_epoch=1, decoder_id="csp_lda")

    out_dir = rec.stop_and_flush()
    assert rec.dropped_items == 0

    eeg_dir = out_dir / "sub-01" / "ses-01" / "eeg"
    fif_path = eeg_dir / "sub-01_ses-01_task-motorimagery_eeg.fif"
    assert fif_path.exists()
    assert (out_dir / "dataset_description.json").exists()
    assert (out_dir / "participants.tsv").exists()
    assert (eeg_dir / "sub-01_ses-01_task-motorimagery_eeg.json").exists()

    # Reload via MNE and assert exact lossless sample fidelity & channel order
    raw = mne.io.read_raw_fif(fif_path, preload=True, verbose=False)
    assert raw.n_times == n_samples
    assert list(raw.ch_names) == STANDARD_64_CHANNELS
    assert "Fp1" in raw.info["bads"]
    assert np.max(np.abs(raw.get_data() - data)) < 1e-9

    # Verify channels.tsv marks Fp1 bad
    with (eeg_dir / "sub-01_ses-01_task-motorimagery_channels.tsv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == 64
    assert rows[0]["name"] == "Fp1" and rows[0]["status"] == "bad"

    # Verify events.tsv & predictions.tsv counts
    with (eeg_dir / "sub-01_ses-01_task-motorimagery_events.tsv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f, delimiter="\t"))) == 30
    with (out_dir / "derivatives" / "neuromap" / "sub-01_ses-01_task-motorimagery_predictions.tsv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f, delimiter="\t"))) == 100

    # Verify provenance.json
    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["n_samples"] == n_samples
    assert prov["n_events"] == 30
    assert prov["n_predictions"] == 100
    assert len(prov["eeg_sha256"]) == 64
    assert len(prov["decoder_sha256"]) == 64
    assert prov["git_commit"] != ""


def test_bids_bounded_queue_reports_drops(tmp_path):
    rec = BIDSSessionRecorder(
        output_root=tmp_path / "drops",
        sfreq=160.0,
        channel_names=STANDARD_64_CHANNELS,
        queue_maxsize=2,
    )
    # Do NOT start writer thread yet -> queue fills cleanly without blocking
    rec._running = True
    pushed = [rec.push_eeg(np.zeros((64, 16))) for _ in range(10)]
    assert sum(pushed) == 2
    assert rec.dropped_items == 8
    rec._running = False


def test_export_full_session_bids_from_loader(tmp_path):
    loader = EEGDataLoader()
    loader._generate_procedural_eeg()
    out = export_full_session_bids(tmp_path / "loader_bids", loader)
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["n_samples"] == loader.n_samples
    assert prov["n_samples"] > 5000
    assert prov["n_events"] == len(loader.events)
