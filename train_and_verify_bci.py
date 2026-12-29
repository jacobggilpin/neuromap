"""Train MI decoder (CSP+LDA, FBCSP, or Riemannian TS+EA), save, and verify QThread worker."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PyQt5.QtCore import QCoreApplication, QMetaObject, Qt, QThread, QTimer

from neuromap.bci_worker import BCIDecoderWorker, EEGRingBuffer
from neuromap.decoder import create_decoder, list_decoders, load_eegmmidb_subject

DEFAULT_MODEL_NAMES = {
    "csp_lda": "mi_csp_lda.joblib",
    "fbcsp": "mi_fbcsp.joblib",
    "riemannian_ts": "mi_riemannian_ts.joblib",
}


def train_and_save(
    decoder_id: str = "csp_lda",
    subject: int = 1,
    cv_protocol: str = "kfold",
    include_rest: bool = False,
    window_sec: float | None = None,
    output_path: Path | None = None,
) -> tuple[Path, object, dict]:
    print(f"[1/2] Loading Subject {subject} (runs 4, 8, 12) and training {decoder_id}...")
    raw = load_eegmmidb_subject(subject=subject, runs=[4, 8, 12])
    decoder = create_decoder(decoder_id)
    metrics = decoder.train(
        raw,
        include_rest=include_rest,
        window_sec=window_sec,
        cv_protocol=cv_protocol,
    )

    model_path = output_path or (ROOT_DIR / "models" / DEFAULT_MODEL_NAMES.get(decoder_id, f"mi_{decoder_id}.joblib"))
    saved_path = decoder.save(model_path)
    print(
        f"      Saved -> {saved_path} | "
        f"Epochs: {metrics['n_epochs']} | "
        f"{cv_protocol.upper()} Acc: {metrics['cv_accuracy'] * 100:.2f}% | "
        f"ITR: {metrics['wolpaw_itr']:.2f} bits/min"
    )
    return saved_path, raw, decoder.labels


def verify_worker_pipeline(model_path: Path, raw, labels: dict[int, str], window_sec: float = 2.0) -> int:
    print("[2/2] Verifying EEGRingBuffer + BCIDecoderWorker on QThread...")
    app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    sfreq = float(raw.info["sfreq"])
    window_samples = max(1, int(round(window_sec * sfreq)))
    ring_buffer = EEGRingBuffer(n_channels=64, window_samples=window_samples)
    sample_window = raw.get_data(picks="eeg", start=160, stop=160 + window_samples)
    ring_buffer.push(sample_window)
    assert ring_buffer.is_ready, "Ring buffer failed to reach ready state."

    thread = QThread()
    worker = BCIDecoderWorker(
        ring_buffer=ring_buffer,
        model_path=model_path,
        sfreq=sfreq,
        hop_ms=50,
    )
    worker.moveToThread(thread)

    valid_labels = set(labels.values()) | {"Rest"}
    state = {"code": 1, "done": False}
    timeout_timer = QTimer()
    timeout_timer.setSingleShot(True)

    def shutdown(code: int) -> None:
        if state["done"]:
            return
        state["done"] = True
        state["code"] = code
        timeout_timer.stop()
        worker.request_stop()
        if thread.isRunning():
            QMetaObject.invokeMethod(worker, "stop", Qt.QueuedConnection)
            thread.quit()
            if not thread.wait(3000):
                print("      WARN -> Worker thread did not exit in 3000 ms.", file=sys.stderr)
                thread.terminate()
                thread.wait(1000)
        app.exit(code)

    def on_prediction(label: str, confidence: float, latency_ms: float) -> None:
        valid = (
            label in valid_labels
            and math.isfinite(confidence)
            and 0.0 <= confidence <= 1.0
            and math.isfinite(latency_ms)
            and latency_ms >= 0.0
        )
        if not valid:
            on_error(f"Invalid prediction payload: {(label, confidence, latency_ms)}")
            return
        print(
            f"      PASS -> Prediction: {label} ({confidence * 100:.1f}%) | "
            f"Latency: {latency_ms:.3f} ms"
        )
        shutdown(0)

    def on_error(msg: str) -> None:
        print(f"      FAIL -> {msg}", file=sys.stderr)
        shutdown(1)

    thread.started.connect(worker.start)
    worker.prediction_ready.connect(on_prediction, Qt.QueuedConnection)
    worker.error_occurred.connect(on_error, Qt.QueuedConnection)
    thread.finished.connect(worker.deleteLater)

    timeout_timer.timeout.connect(lambda: on_error("Timed out waiting for prediction_ready."))
    timeout_timer.start(5000)

    thread.start()
    app.exec_()
    return state["code"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and verify a Neuromap MI BCI decoder.")
    parser.add_argument("--decoder", default="csp_lda", choices=list_decoders())
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--protocol", default="kfold", choices=["kfold", "runwise"])
    parser.add_argument("--include-rest", action="store_true")
    parser.add_argument("--window-sec", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    try:
        model_path, raw, labels = train_and_save(
            decoder_id=args.decoder,
            subject=args.subject,
            cv_protocol=args.protocol,
            include_rest=args.include_rest,
            window_sec=args.window_sec,
            output_path=args.output,
        )
        return verify_worker_pipeline(model_path, raw, labels, window_sec=args.window_sec or 2.0)
    except Exception as exc:
        print(f"      FAIL -> {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())