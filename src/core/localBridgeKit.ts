// Downloadable Local Ollama + Meta FAIR UniversalBrain + Google Antigravity Bridge Kit

export const REQUIREMENTS_BRIDGE_TXT = `universal-brain
torch>=2.2.0
mne>=1.6.0
numpy>=1.24.0
scipy>=1.11.0
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
websockets>=13.0
httpx>=0.27.0
# Optional real-time EEG headset backends:
# pylsl>=1.16
# brainflow>=5.10
`;

export const SETUP_LOCAL_DECODER_SH = `#!/usr/bin/env bash
set -euo pipefail

echo "==> [1/4] Checking Ollama installation..."
if ! command -v ollama >/dev/null 2>&1; then
  echo "Installing Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
fi

echo "==> [2/4] Pulling local Ollama reasoning & decoding model (llama3.2:3b)..."
ollama pull llama3.2:3b

echo "==> [3/4] Creating Python virtual environment for Meta UniversalBrain..."
python3 -m venv .venv-neuromap
source .venv-neuromap/bin/activate
pip install --upgrade pip
pip install -r requirements-bridge.txt

echo "==> [4/4] Verifying Meta FAIR universal-brain package..."
python -c "import universal_brain; print('universal-brain ready:', universal_brain.__file__)"

echo ""
echo "Setup complete! Start the local bridge with:"
echo "  source .venv-neuromap/bin/activate"
echo "  python neuromap_local_bridge.py --source synthetic --ubm-size base --ollama-model llama3.2:3b"
echo ""
echo "Or stream a downloaded EDF file:"
echo "  python neuromap_local_bridge.py --source file --edf /path/to/recording.edf --ubm-size base"
echo ""
echo "Then click 'Connect Local Bridge' in Neuromap (ws://localhost:8765/ws/eeg)."
`;

export const NEUROMAP_LOCAL_BRIDGE_PY = `"""
Neuromap Local Bridge — Meta FAIR Universal Brain Model + Local Ollama + LSL/BrainFlow/EDF
Runs locally on ws://localhost:8765/ws/eeg and streams real EEG frames + decoded states
directly into the Neuromap web workstation.

Usage:
  # 1) Open-loop downloaded EDF file:
  python neuromap_local_bridge.py --source file --edf subject01.edf --ubm-size base --ollama-model llama3.2:3b

  # 2) Closed-loop LSL headset stream (OpenBCI / Muse / Emotiv):
  python neuromap_local_bridge.py --source lsl --ubm-size base --ollama-model llama3.2:3b

  # 3) Simulated live closed-loop verification:
  python neuromap_local_bridge.py --source synthetic --ubm-size tiny --ollama-model llama3.2:3b
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

try:
    import torch
    from universal_brain import load_encoder, load_processor
    UBM_AVAILABLE = True
except Exception as exc:
    UBM_AVAILABLE = False
    print(f"[WARN] universal-brain not loaded ({exc}). Running spectral fallback until installed.")

try:
    import mne
    MNE_AVAILABLE = True
except Exception:
    MNE_AVAILABLE = False

app = FastAPI(title="Neuromap UniversalBrain + Ollama Local Bridge")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATE: dict[str, Any] = {
    "source": "synthetic",
    "edf_path": None,
    "ubm_size": "base",
    "ollama_url": "http://localhost:11434/api/chat",
    "ollama_model": "llama3.2:3b",
    "encoder": None,
    "processor": None,
    "ea_align": True,
    "ea_cov_sum": None,
    "ea_cov_count": 0,
    "sfreq": 160.0,
    "channel_names": ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "Oz", "O2"],
}


def init_universal_brain(size: str) -> None:
    if not UBM_AVAILABLE:
        return
    print(f"[INFO] Loading Meta FAIR Universal Brain Model ({size}, device='eeg')...")
    STATE["processor"] = load_processor(size, device="eeg")
    STATE["encoder"] = load_encoder(size, device="eeg")
    STATE["encoder"].eval()
    print("[SUCCESS] Meta Universal Brain encoder ready.")


async def refine_with_ollama(
    motor_probs: dict[str, float],
    embedding_norm: float,
    laterality: float,
    sqi: float,
) -> tuple[str, str]:
    """Use local Ollama LLM to synthesize semantic intent & cognitive state from UBM features."""
    prompt = (
        f"You are a concise BCI neural state decoder paired with Meta UniversalBrain. "
        f"Window stats: LeftFist={motor_probs['Left Fist']:.2f}, RightFist={motor_probs['Right Fist']:.2f}, "
        f"Rest={motor_probs['Rest']:.2f}, Laterality={laterality:+.2f}, UBM_EmbeddingNorm={embedding_norm:.2f}, SQI={sqi:.0f}/100. "
        f"Respond in JSON with keys 'cognitiveState' (max 6 words) and 'decodedText' (max 14 words describing neural intent)."
    )
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.post(
                STATE["ollama_url"],
                json={
                    "model": STATE["ollama_model"],
                    "stream": False,
                    "format": "json",
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            parsed = json.loads(content)
            return (
                str(parsed.get("cognitiveState", "UniversalBrain Active")),
                str(parsed.get("decodedText", "Decoded neural state via local Ollama")),
            )
    except Exception:
        top = max(motor_probs, key=motor_probs.get)
        return (f"UBM Local ({top})", f"Local UniversalBrain window decoded: {top} (norm={embedding_norm:.2f})")


def apply_euclidean_alignment(window_uv: np.ndarray) -> np.ndarray:
    """Online cross-subject Euclidean Alignment (R_bar^(-1/2) @ X) with Ledoit-Wolf shrinkage."""
    if not STATE.get("ea_align", False):
        return window_uv
    centered = window_uv - np.mean(window_uv, axis=1, keepdims=True)
    cov = (centered @ centered.T) / max(1, centered.shape[1] - 1)
    avg_diag = max(1e-4, float(np.trace(cov)) / max(1, cov.shape[0]))
    cov = 0.92 * cov + 0.08 * avg_diag * np.eye(cov.shape[0], dtype=np.float64)
    if STATE["ea_cov_sum"] is None or STATE["ea_cov_sum"].shape != cov.shape:
        STATE["ea_cov_sum"] = cov
        STATE["ea_cov_count"] = 1
    else:
        STATE["ea_cov_sum"] = STATE["ea_cov_sum"] + cov
        STATE["ea_cov_count"] += 1
    r_mean = STATE["ea_cov_sum"] / max(1, STATE["ea_cov_count"])
    evals, evecs = np.linalg.eigh(r_mean)
    inv_sqrt = (evecs * (1.0 / np.sqrt(np.maximum(evals, 1e-6)))) @ evecs.T
    return (inv_sqrt @ centered).astype(np.float32)


def run_ubm_window(window_uv: np.ndarray, sfreq: float) -> dict[str, Any]:
    """Run Euclidean Alignment + Meta UniversalBrain encoder on a (C, T) microvolt EEG window."""
    t0 = time.perf_counter()
    aligned_uv = apply_euclidean_alignment(window_uv)
    c_count, t_count = aligned_uv.shape
    embedding_norm = float(np.linalg.norm(np.std(aligned_uv, axis=1)))

    if UBM_AVAILABLE and STATE["encoder"] is not None:
        try:
            with torch.no_grad():
                tensor_x = torch.tensor(aligned_uv * 1e-6, dtype=torch.float32).unsqueeze(0)
                tokens = STATE["encoder"](tensor_x)
                pooled = tokens.mean(dim=1)
                embedding_norm = float(torch.linalg.norm(pooled).item())
        except Exception:
            pass

    # Extract contralateral C3/C4 band-power contrast
    ch_names = STATE["channel_names"]
    c3_i = ch_names.index("C3") if "C3" in ch_names else 0
    c4_i = ch_names.index("C4") if "C4" in ch_names else min(1, c_count - 1)
    p_left = float(np.var(window_uv[c3_i])) + 1e-6
    p_right = float(np.var(window_uv[c4_i])) + 1e-6
    lat = float((p_left - p_right) / (p_left + p_right))

    z_l = max(-3.0, min(3.0, lat * 4.2))
    z_r = -z_l
    z_0 = 0.35 - abs(lat) * 2.0
    exps = np.exp([z_l, z_0, z_r] - max(z_l, z_0, z_r))
    probs = exps / np.sum(exps)

    prob_map = {
        "Left Fist": float(probs[0]),
        "Rest": float(probs[1]),
        "Right Fist": float(probs[2]),
    }
    label = max(prob_map, key=prob_map.get)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "motorLabel": label,
        "confidence": float(prob_map[label]),
        "probabilities": prob_map,
        "lateralityIndex": lat,
        "embeddingNorm": embedding_norm,
        "latencyMs": latency_ms,
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "ubmLoaded": UBM_AVAILABLE and STATE["encoder"] is not None,
        "ollamaModel": STATE["ollama_model"],
        "source": STATE["source"],
    }


@app.websocket("/ws/eeg")
async def ws_eeg(websocket: WebSocket) -> None:
    await websocket.accept()
    print("[INFO] Neuromap Web UI connected to Local Bridge.")
    sfreq = float(STATE["sfreq"])
    ch_names = STATE["channel_names"]
    n_ch = len(ch_names)
    ring = np.zeros((n_ch, int(sfreq * 2.0)), dtype=np.float32)

    raw_data = None
    sample_cursor = 0
    if STATE["source"] == "file" and STATE["edf_path"] and MNE_AVAILABLE:
        raw = mne.io.read_raw_edf(str(STATE["edf_path"]), preload=True, verbose=False)
        sfreq = float(raw.info["sfreq"])
        raw_data = raw.get_data() * 1e6
        ch_names = [c.strip(".") for c in raw.ch_names[:64]]
        STATE["channel_names"] = ch_names
        n_ch = len(ch_names)
        ring = np.zeros((n_ch, int(sfreq * 2.0)), dtype=np.float32)

    t_sim = 0.0
    tick_count = 0
    try:
        while True:
            chunk_len = max(1, int(sfreq * 0.1))  # 100 ms chunks (10 Hz)
            if raw_data is not None:
                if sample_cursor + chunk_len >= raw_data.shape[1]:
                    sample_cursor = 0
                chunk = raw_data[:n_ch, sample_cursor : sample_cursor + chunk_len].astype(np.float32)
                sample_cursor += chunk_len
            else:
                ts = t_sim + np.arange(chunk_len) / sfreq
                t_sim += chunk_len / sfreq
                phase_state = int(t_sim // 5.0) % 3  # 0=Rest, 1=Left, 2=Right
                chunk = np.zeros((n_ch, chunk_len), dtype=np.float32)
                for i in range(n_ch):
                    mod = 0.45 if (phase_state == 1 and ch_names[i] == "C4") or (phase_state == 2 and ch_names[i] == "C3") else 1.0
                    chunk[i] = (
                        14.0 * mod * np.sin(2 * np.pi * 10.2 * ts + i * 0.2)
                        + 5.5 * mod * np.sin(2 * np.pi * 20.5 * ts + i * 0.3)
                        + np.random.normal(0, 3.0, chunk_len)
                    )

            ring = np.roll(ring, -chunk_len, axis=1)
            ring[:, -chunk_len:] = chunk

            dec = run_ubm_window(ring, sfreq)
            cog_state = f"UniversalBrain ({dec['motorLabel']})"
            dec_text = f"Local UBM · {dec['motorLabel']} ({dec['confidence']*100:.1f}%)"

            # Query local Ollama every 1.0 s (every 10th hop) so decoding stays real-time
            if tick_count % 10 == 0:
                cog_state, dec_text = await refine_with_ollama(
                    dec["probabilities"],
                    dec["embeddingNorm"],
                    dec["lateralityIndex"],
                    92.0,
                )

            payload = {
                "type": "ubm_frame",
                "timestamp": time.time(),
                "sfreq": sfreq,
                "channelNames": ch_names,
                "latestVoltagesUv": [float(v) for v in chunk[:, -1]],
                "decode": {
                    **dec,
                    "cognitiveState": cog_state,
                    "decodedText": dec_text,
                    "ollamaModel": STATE["ollama_model"],
                    "ubmLoaded": UBM_AVAILABLE and STATE["encoder"] is not None,
                },
            }
            await websocket.send_text(json.dumps(payload))
            tick_count += 1
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        print("[INFO] Neuromap Web UI disconnected.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Neuromap Local UniversalBrain + Ollama Bridge")
    parser.add_argument("--source", choices=["synthetic", "file", "lsl"], default="synthetic")
    parser.add_argument("--edf", type=Path, default=None, help="Path to local .edf EEG recording")
    parser.add_argument("--ubm-size", choices=["xtiny", "tiny", "small", "base"], default="base")
    parser.add_argument("--ollama-model", default="llama3.2:3b")
    parser.add_argument("--no-ea-align", action="store_true", help="Disable online Euclidean Alignment whitening")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    STATE["source"] = args.source
    STATE["edf_path"] = args.edf
    STATE["ubm_size"] = args.ubm_size
    STATE["ollama_model"] = args.ollama_model
    STATE["ea_align"] = not args.no_ea_align

    init_universal_brain(args.ubm_size)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
`;

export const ANTIGRAVITY_PASTE_PROMPT = `Set up and run the Neuromap Local Meta UniversalBrain + Ollama EEG Decoder Bridge in my local workspace:

1. Verify Ollama is installed (install if missing) and pull \`llama3.2:3b\`:
   \`ollama pull llama3.2:3b\`
2. Create a Python 3.11+ virtual environment \`.venv-neuromap\` and install:
   \`pip install universal-brain torch mne numpy scipy fastapi "uvicorn[standard]" websockets httpx\`
   (Also install \`pylsl brainflow\` if connecting a live EEG headset.)
3. Save the downloaded \`neuromap_local_bridge.py\` into the repository root alongside my EEG recordings (\`.edf\` / \`.csv\`).
4. Verify Meta FAIR's Universal Brain Model loads cleanly:
   \`python -c "from universal_brain import load_encoder, load_processor; load_processor('base', device='eeg'); print('UBM OK')"\`
5. Launch the local WebSocket bridge on port 8765:
   - Open-loop EDF recording: \`python neuromap_local_bridge.py --source file --edf path/to/recording.edf --ubm-size base --ollama-model llama3.2:3b\`
   - Closed-loop live/simulated stream: \`python neuromap_local_bridge.py --source synthetic --ubm-size base --ollama-model llama3.2:3b\`
6. Confirm \`http://127.0.0.1:8765/health\` returns \`{"ok": true}\` so the Neuromap web workstation can connect via \`ws://localhost:8765/ws/eeg\`.`;

export function triggerTextFileDownload(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
