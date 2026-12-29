"""Train Subject 1 MI decoder, save to disk, and verify QThread worker end-to-end."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PyQt5.QtCore import QCoreApplication, QMetaObject, Qt, QThread, QTimer

from neuromap.bci_worker import BCIDecoderWorker, EEGRingBuffer
from neuromap.decoder import LABELS, MotorImageryDecoder, load_eegmmidb_subject

MODEL_PATH = ROOT_DIR / "models" / "mi_csp_lda.joblib"


def train_and_save() -> tuple[Path, object]:
    print("[1/2] Loading Subject 1 (runs 4, 8, 12) and training CSP+LDA...")
    raw = load_eegmmidb_subject(subject=1, runs=[4, 8, 12])
    decoder = MotorImageryDecoder()
    metrics = decoder.train(raw)

    saved_path = decoder.save(MODEL_PATH)
    print(
        f"      Saved -> {saved_path} | "
        f"Epochs: {metrics['n_epochs']} | "
        f"5-Fold CV: {metrics['cv_accuracy'] * 100:.2f}% | "
        f"ITR: {metrics['wolpaw_itr']:.2f} bits/min"
    )
    return saved_path, raw


def verify_worker_pipeline(model_path: Path, raw) -> int:
    print("[2/2] Verifying EEGRingBuffer + BCIDecoderWorker on QThread...")
    app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    sfreq = float(raw.info["sfreq"])
    window_samples = max(1, int(round(2.0 * sfreq)))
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
            label in LABELS.values()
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
    try:
        model_path, raw = train_and_save()
        return verify_worker_pipeline(model_path, raw)
    except Exception as exc:
        print(f"      FAIL -> {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())