"""Side-by-side EEGMMIDB benchmark for CSP+LDA, FBCSP, and Riemannian TS (+EA)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mne
import numpy as np

from ..decoder import _benchmark_latency_ms, create_decoder, load_eegmmidb_subject
from ..decoders.base import compute_wolpaw_itr, extract_mi_epochs
from ..decoders.riemannian import EuclideanAligner


def _eval_within_subject(
    subjects: list[int],
    decoder_specs: list[tuple[str, str, dict[str, Any]]],
    cv_protocol: str = "runwise",
    window_sec: float | None = 2.0,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    cached: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float, list[str]]] = {}
    for subj in subjects:
        raw = load_eegmmidb_subject(subj, runs=[4, 8, 12])
        X, y, groups, _ = extract_mi_epochs(raw, tmin=0.5, tmax=3.5, window_sec=window_sec)
        ch_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
        cached[subj] = (X, y, groups, float(raw.info["sfreq"]), ch_names)

    for label, decoder_id, kwargs in decoder_specs:
        accs, itrs, briers, kappas, lats = [], [], [], [], []
        per_subj = []
        for subj in subjects:
            X, y, groups, sfreq, ch_names = cached[subj]
            dec = create_decoder(decoder_id, **kwargs)
            metrics = dec.fit(X, y, sfreq=sfreq, channel_names=ch_names, groups=groups, cv_protocol=cv_protocol)
            lat = _benchmark_latency_ms(dec, window_samples=X.shape[2], n_calls=50)
            accs.append(metrics["cv_accuracy"] * 100.0)
            itrs.append(metrics["wolpaw_itr"])
            if np.isfinite(metrics.get("brier_score", np.nan)):
                briers.append(metrics["brier_score"])
            if np.isfinite(metrics.get("cohen_kappa", np.nan)):
                kappas.append(metrics["cohen_kappa"])
            lats.append(lat)
            per_subj.append({"subject": subj, **metrics, "med_latency_ms": lat})

        results.append(
            {
                "name": label,
                "decoder_id": decoder_id,
                "protocol": cv_protocol,
                "mean_acc_pct": float(np.mean(accs)),
                "std_acc_pct": float(np.std(accs)),
                "mean_itr": float(np.mean(itrs)),
                "std_itr": float(np.std(itrs)),
                "mean_kappa": float(np.mean(kappas)) if kappas else float("nan"),
                "mean_brier": float(np.mean(briers)) if briers else float("nan"),
                "med_latency_ms": float(np.mean(lats)),
                "subjects": per_subj,
            }
        )
    return results


def _eval_loso(
    subjects: list[int],
    decoder_specs: list[tuple[str, str, dict[str, Any]]],
    window_sec: float | None = 2.0,
) -> list[dict[str, Any]]:
    """Leave-One-Subject-Out (LOSO) cross-subject evaluation."""
    if len(subjects) < 2:
        return []
    cached: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for subj in subjects:
        raw = load_eegmmidb_subject(subj, runs=[4, 8, 12])
        X, y, _, _ = extract_mi_epochs(raw, tmin=0.5, tmax=3.5, window_sec=window_sec)
        cached[subj] = (X, y, float(raw.info["sfreq"]))

    results: list[dict[str, Any]] = []
    for label, decoder_id, kwargs in decoder_specs:
        accs, itrs = [], []
        use_target_ea = bool(kwargs.get("use_ea", False))
        for test_subj in subjects:
            X_tr_list, y_tr_list = [], []
            for s in subjects:
                if s == test_subj:
                    continue
                Xs, ys, sfreq = cached[s]
                if use_target_ea:
                    Xs = EuclideanAligner().fit_transform_unlabeled(Xs)
                X_tr_list.append(Xs)
                y_tr_list.append(ys)
            X_tr = np.concatenate(X_tr_list, axis=0)
            y_tr = np.concatenate(y_tr_list, axis=0)
            X_te, y_te, sfreq = cached[test_subj]
            if use_target_ea:
                X_te = EuclideanAligner().fit_transform_unlabeled(X_te)

            dec = create_decoder(decoder_id, **{**kwargs, "use_ea": False} if decoder_id == "riemannian_ts" else kwargs)
            dec.pipeline = dec._build_pipeline(X_tr.shape[1], sfreq)
            dec.sfreq = sfreq
            dec.n_channels = X_tr.shape[1]
            X_tr_p = dec._preprocess(X_tr, sfreq)
            X_te_p = dec._preprocess(X_te, sfreq)
            dec.pipeline.fit(X_tr_p, y_tr)
            preds = dec.pipeline.predict(X_te_p)
            acc = float(np.mean(preds == y_te))
            accs.append(acc * 100.0)
            itrs.append(compute_wolpaw_itr(acc, n_classes=2, trial_duration_sec=window_sec or 3.0))

        results.append(
            {
                "name": label,
                "decoder_id": decoder_id,
                "protocol": "loso",
                "mean_acc_pct": float(np.mean(accs)),
                "std_acc_pct": float(np.std(accs)),
                "mean_itr": float(np.mean(itrs)),
                "std_itr": float(np.std(itrs)),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Neuromap BCI decoders on PhysioNet EEGMMIDB.")
    parser.add_argument("--subjects", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--protocol", choices=["kfold", "runwise", "loso", "all"], default="runwise")
    parser.add_argument("--window-sec", type=float, default=2.0)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/eegmmidb_leaderboard.json"))
    args = parser.parse_args()

    mne.set_log_level("WARNING")
    specs: list[tuple[str, str, dict[str, Any]]] = [
        ("CSP+LDA", "csp_lda", {"n_components": 6}),
        ("FBCSP (9-band)", "fbcsp", {"n_components": 4, "k_best": 12}),
        ("Riemannian TS (no EA)", "riemannian_ts", {"use_ea": False}),
        ("Riemannian TS + EA", "riemannian_ts", {"use_ea": True}),
    ]

    t0 = time.perf_counter()
    report: dict[str, Any] = {"subjects": args.subjects, "window_sec": args.window_sec, "runs": {}}

    if args.protocol in ("kfold", "runwise", "all"):
        protos = ["kfold", "runwise"] if args.protocol == "all" else [args.protocol]
        for proto in protos:
            res = _eval_within_subject(args.subjects, specs, cv_protocol=proto, window_sec=args.window_sec)
            report["runs"][proto] = res
            print(f"\n=== EEGMMIDB {proto.upper()} ({len(args.subjects)} subjects, {args.window_sec:.1f}s window) ===")
            print(f"{'Decoder':<24} | {'Acc (%)':>16} | {'ITR (bits/m)':>16} | {'Kappa':>6} | {'Brier':>6} | {'Lat (ms)':>8}")
            print("-" * 88)
            for row in res:
                print(
                    f"{row['name']:<24} | "
                    f"{row['mean_acc_pct']:>6.2f} +/- {row['std_acc_pct']:<5.2f} | "
                    f"{row['mean_itr']:>6.2f} +/- {row['std_itr']:<5.2f} | "
                    f"{row['mean_kappa']:>6.3f} | {row['mean_brier']:>6.3f} | {row['med_latency_ms']:>8.3f}"
                )

    if args.protocol in ("loso", "all"):
        res = _eval_loso(args.subjects, specs, window_sec=args.window_sec)
        report["runs"]["loso"] = res
        print(f"\n=== EEGMMIDB LOSO ({len(args.subjects)} subjects, {args.window_sec:.1f}s window) ===")
        print(f"{'Decoder':<24} | {'Acc (%)':>16} | {'ITR (bits/m)':>16}")
        print("-" * 64)
        for row in res:
            print(
                f"{row['name']:<24} | "
                f"{row['mean_acc_pct']:>6.2f} +/- {row['std_acc_pct']:<5.2f} | "
                f"{row['mean_itr']:>6.2f} +/- {row['std_itr']:<5.2f}"
            )

    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved leaderboard -> {args.out} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
