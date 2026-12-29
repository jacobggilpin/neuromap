"""Train Subject 1 MI decoder, save to disk, and verify QThread worker end-to-end."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PyQt5.QtCore import QCoreApplication, QMetaObject, Qt, QThread, QTimer

from neuromap.bci_worker import BCIDecoderWorker, EEGRingBuffer
from neuromap.decoder import MotorImageryDecoder, load_eegmmidb_subject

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
    app = QCoreApplication(sys.argv)

    ring_buffer = EEGRingBuffer(n_channels=64, window_samples=320)
    sample_window = raw.get_data(picks="eeg", start=160, stop=480)
    ring_buffer.push(sample_window)
    assert ring_buffer.is_ready, "Ring buffer failed to reach ready state."

    thread = QThread()
    worker = BCIDecoderWorker(
        ring_buffer=ring_buffer,
        model_path=model_path,
        sfreq=float(raw.info["sfreq"]),
        hop_ms=50,
    )
    worker.moveToThread(thread)

    exit_code = {"value": 1}

    def shutdown(code: int) -> None:
        exit_code["value"] = code
        QMetaObject.invokeMethod(worker, "stop", Qt.BlockingQueuedConnection)
        thread.quit()
        thread.wait(2000)
        app.exit(code)

    def on_prediction(label: str, confidence: float, latency_ms: float) -> None:
        print(
            f"      PASS -> Prediction: {label} ({confidence * 100:.1f}%) | "
            f"Latency: {latency_ms:.3f} ms"
        )
        shutdown(0)

    def on_error(msg: str) -> None:
        print(f"      FAIL -> {msg}", file=sys.stderr)
        shutdown(1)

    thread.started.connect(worker.start)
    worker.prediction_ready.connect(on_prediction)
    worker.error_occurred.connect(on_error)

    QTimer.singleShot(5000, lambda: on_error("Timed out waiting for prediction_ready."))

    thread.start()
    app.exec_()
    return exit_code["value"]


def main() -> int:
    model_path, raw = train_and_save()
    return verify_worker_pipeline(model_path, raw)


if __name__ == "__main__":
    raise SystemExit(main())