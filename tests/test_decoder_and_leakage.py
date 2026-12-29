"""Tests for Wolpaw ITR, zero data leakage, determinism, serialization, and PhysioNet integration."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pytest
from mne.decoding import CSP
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from conftest import make_synthetic_mi_raw
from neuromap.config import STANDARD_64_CHANNELS
from neuromap.decoder import MotorImageryDecoder, compute_wolpaw_itr, load_eegmmidb_subject


# ==============================================================================
# Wolpaw ITR tests
# ==============================================================================


class TestWolpawITR:
    def test_exact_values_and_edge_cases(self):
        # Chance accuracy -> 0.0
        assert compute_wolpaw_itr(0.5, n_classes=2, trial_duration_sec=3.0) == 0.0
        assert compute_wolpaw_itr(0.25, n_classes=4, trial_duration_sec=3.0) == 0.0
        # Below chance -> 0.0
        assert compute_wolpaw_itr(0.3, n_classes=2, trial_duration_sec=3.0) == 0.0
        # 100% accuracy -> log2(N) * 60 / T
        assert compute_wolpaw_itr(1.0, n_classes=2, trial_duration_sec=3.0) == pytest.approx(20.0)
        assert compute_wolpaw_itr(1.0, n_classes=4, trial_duration_sec=4.0) == pytest.approx(30.0)
        # Known intermediate value: N=2, P=0.8, T=3.0
        expected_bpt = math.log2(2) + 0.8 * math.log2(0.8) + 0.2 * math.log2(0.2)
        assert compute_wolpaw_itr(0.8, n_classes=2, trial_duration_sec=3.0) == pytest.approx(
            expected_bpt * 20.0
        )
        # Edge cases: NaN/Inf, <=1 classes, <=0 duration
        assert compute_wolpaw_itr(float("nan"), n_classes=2, trial_duration_sec=3.0) == 0.0
        assert compute_wolpaw_itr(float("inf"), n_classes=2, trial_duration_sec=3.0) == 0.0
        assert compute_wolpaw_itr(float("-inf"), n_classes=2, trial_duration_sec=3.0) == 0.0
        assert compute_wolpaw_itr(0.9, n_classes=1, trial_duration_sec=3.0) == 0.0
        assert compute_wolpaw_itr(0.9, n_classes=0, trial_duration_sec=3.0) == 0.0
        assert compute_wolpaw_itr(0.9, n_classes=-2, trial_duration_sec=3.0) == 0.0
        assert compute_wolpaw_itr(0.9, n_classes=2, trial_duration_sec=0.0) == 0.0
        assert compute_wolpaw_itr(0.9, n_classes=2, trial_duration_sec=-5.0) == 0.0


# ==============================================================================
# Zero data leakage verification
# ==============================================================================


class TestZeroDataLeakage:
    def test_csp_fit_strictly_inside_each_cv_fold(self):
        """Spy transformer verifies fit() never sees test-fold samples during CV."""
        raw = make_synthetic_mi_raw(sfreq=160.0, n_trials_per_class=10, seed=11, separable=True)

        call_log: list[dict[str, object]] = []

        class SpyCSP(BaseEstimator, TransformerMixin):
            def __init__(self, n_components=6):
                self.n_components = n_components
                self._inner = CSP(
                    n_components=n_components, reg="ledoit_wolf", log=True, norm_trace=False
                )
                self._record: dict[str, object] = {}

            def fit(self, X, y=None):
                hashes = frozenset(np.ascontiguousarray(X[i]).tobytes() for i in range(len(X)))
                self._record = {"fit": hashes, "val": None}
                call_log.append(self._record)
                self._inner.fit(X, y)
                return self

            def fit_transform(self, X, y=None, **fit_params):
                hashes = frozenset(np.ascontiguousarray(X[i]).tobytes() for i in range(len(X)))
                self._record = {"fit": hashes, "val": None}
                call_log.append(self._record)
                return self._inner.fit_transform(X, y)

            def transform(self, X):
                hashes = frozenset(np.ascontiguousarray(X[i]).tobytes() for i in range(len(X)))
                self._record["val"] = hashes
                return self._inner.transform(X)

        def build_spy_pipeline(self_dec, *_args, **_kwargs):
            return Pipeline(
                [
                    ("csp", SpyCSP(n_components=self_dec.n_components)),
                    ("lda", LinearDiscriminantAnalysis()),
                ]
            )

        dec = MotorImageryDecoder(n_components=6)
        with patch.object(MotorImageryDecoder, "_build_pipeline", build_spy_pipeline):
            metrics = dec.train(raw)

        assert metrics["n_splits"] == 5
        # 5 CV fold fits + 1 final full-data fit
        assert len(call_log) == 6
        cv_folds = call_log[:5]
        final_fit = call_log[5]

        all_test_union: set[bytes] = set()
        for fold in cv_folds:
            fit_hashes = fold["fit"]
            val_hashes = fold["val"]
            assert isinstance(fit_hashes, frozenset) and len(fit_hashes) > 0
            assert isinstance(val_hashes, frozenset) and len(val_hashes) > 0
            # Strict disjointness: no test-fold epoch ever enters fit()
            assert fit_hashes.isdisjoint(val_hashes), "Data leakage: test epoch appeared in fit()!"
            assert len(fit_hashes) + len(val_hashes) == metrics["n_epochs"]
            all_test_union.update(val_hashes)

        assert len(all_test_union) == metrics["n_epochs"]
        # Final pipeline refit uses all epochs without calling validation transform
        assert len(final_fit["fit"]) == metrics["n_epochs"]
        assert final_fit["val"] is None

    def test_uninformative_data_hovers_near_chance(self):
        raw = make_synthetic_mi_raw(sfreq=160.0, n_trials_per_class=20, seed=42, separable=False)
        dec = MotorImageryDecoder(n_components=6)
        metrics = dec.train(raw)
        # With 40 epochs of pure noise/common signal, CV accuracy should hover near 50% chance
        assert 0.25 <= metrics["cv_accuracy"] <= 0.75, (
            f"Unexpected CV accuracy {metrics['cv_accuracy']:.3f} on uninformative data"
        )


# ==============================================================================
# Deterministic seeding & serialization round-trip
# ==============================================================================


class TestDeterminismAndSerialization:
    def test_deterministic_training_and_predictions(self):
        raw = make_synthetic_mi_raw(sfreq=160.0, n_trials_per_class=10, seed=77, separable=True)
        d1 = MotorImageryDecoder(n_components=6)
        d2 = MotorImageryDecoder(n_components=6)

        m1 = d1.train(raw)
        m2 = d2.train(raw)
        assert m1 == m2

        rng = np.random.default_rng(5)
        win = rng.standard_normal((64, 320)) * 1e-5
        assert d1.predict_window(win, sfreq=160.0) == d2.predict_window(win, sfreq=160.0)

    def test_save_load_roundtrip_dict_payload_and_cross_module_import(
        self, tmp_path: Path, fitted_synthetic_decoder: MotorImageryDecoder
    ):
        # Unfitted save must raise
        unfitted = MotorImageryDecoder()
        with pytest.raises(RuntimeError):
            unfitted.save(tmp_path / "unfitted.joblib")

        out_file = tmp_path / "mi_test.joblib"
        fitted_synthetic_decoder.save(out_file)
        assert out_file.exists()

        # Verify joblib artifact is a plain dict payload, NOT a pickled instance
        raw_payload = joblib.load(out_file)
        assert isinstance(raw_payload, dict)
        assert not isinstance(raw_payload, MotorImageryDecoder)
        for key in ("format_version", "pipeline", "sfreq", "l_freq", "h_freq", "filter_order", "n_components", "labels"):
            assert key in raw_payload

        # Load via neuromap.decoder
        loaded_a = MotorImageryDecoder.load(out_file)
        # Load via src.neuromap.decoder (different module import identity!)
        from src.neuromap.decoder import MotorImageryDecoder as SrcMotorImageryDecoder

        assert SrcMotorImageryDecoder is not MotorImageryDecoder
        loaded_b = SrcMotorImageryDecoder.load(out_file)

        rng = np.random.default_rng(123)
        for _ in range(5):
            win = rng.standard_normal((64, 320)) * 1e-5
            pred_orig = fitted_synthetic_decoder.predict_window(win, sfreq=160.0)
            pred_a = loaded_a.predict_window(win, sfreq=160.0)
            pred_b = loaded_b.predict_window(win, sfreq=160.0)
            assert pred_orig == pred_a
            assert pred_orig == pred_b


# ==============================================================================
# Input validation tests
# ==============================================================================


class TestDecoderValidation:
    def test_predict_window_validation(self, fitted_synthetic_decoder: MotorImageryDecoder):
        unfitted = MotorImageryDecoder()
        with pytest.raises(RuntimeError):
            unfitted.predict_window(np.zeros((64, 320)))

        # Wrong shapes / empty T
        with pytest.raises(ValueError):
            fitted_synthetic_decoder.predict_window(np.zeros((63, 320)))
        with pytest.raises(ValueError):
            fitted_synthetic_decoder.predict_window(np.zeros((64, 0)))
        with pytest.raises(ValueError):
            fitted_synthetic_decoder.predict_window(np.zeros((64,)))
        with pytest.raises(ValueError):
            fitted_synthetic_decoder.predict_window(np.zeros((1, 64, 320)))

        # Non-finite values
        for bad in (np.nan, np.inf, -np.inf):
            w = np.zeros((64, 320))
            w[0, 10] = bad
            with pytest.raises(ValueError, match="non-finite"):
                fitted_synthetic_decoder.predict_window(w)

        # Cutoff >= Nyquist (decoder h_freq=30.0 -> Nyquist must be > 30.0, so sfreq > 60.0)
        with pytest.raises(ValueError, match="Nyquist"):
            fitted_synthetic_decoder.predict_window(np.zeros((64, 320)), sfreq=60.0)
        with pytest.raises(ValueError, match="Nyquist"):
            fitted_synthetic_decoder.predict_window(np.zeros((64, 320)), sfreq=40.0)


# ==============================================================================
# Optional PhysioNet Subject 1 integration test
# ==============================================================================


def test_physionet_subject1_cached_integration():
    s001_dir = Path.home() / "mne_data" / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0" / "S001"
    expected_files = [s001_dir / f"S001R{r:02d}.edf" for r in (4, 8, 12)]
    if not all(p.exists() for p in expected_files):
        pytest.skip("PhysioNet Subject 1 runs [4, 8, 12] not cached in ~/mne_data")

    raw = load_eegmmidb_subject(1, runs=[4, 8, 12])
    assert raw.ch_names == STANDARD_64_CHANNELS
    assert raw.info["sfreq"] == pytest.approx(160.0)

    dec = MotorImageryDecoder()
    metrics = dec.train(raw)
    assert metrics["n_epochs"] > 0
    assert 0.0 <= metrics["cv_accuracy"] <= 1.0
    assert np.isfinite(metrics["wolpaw_itr"])

    sample_win = raw.get_data(start=0, stop=320)
    label, conf = dec.predict_window(sample_win, sfreq=160.0)
    assert label in ("Left Fist", "Right Fist")
    assert np.isfinite(conf)
    assert 0.0 <= conf <= 1.0
