"""Download verified Neuromap-compatible real EEG datasets into ./data/.

Downloads 64-channel 10-05 PhysioNet EEGMMIDB .edf recordings (160 Hz, CC/ODC-By):
  - S001R01_eyes_open.edf         : Resting baseline (eyes open)
  - S001R02_eyes_closed.edf       : Resting baseline (eyes closed, strong alpha)
  - S001R04_left_right_mi.edf     : Motor imagery (left vs right fist, T0/T1/T2)
  - S001R06_fists_feet_mi.edf     : Motor imagery (both fists vs both feet)
  - S002R04_s002_left_right_mi.edf: Subject 2 motor imagery
  - S003R04_s003_left_right_mi.edf: Subject 3 motor imagery

Usage:
  python download_datasets.py
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"

DATASETS: list[tuple[str, str]] = [
    ("S001/S001R01.edf", "S001R01_eyes_open.edf"),
    ("S001/S001R02.edf", "S001R02_eyes_closed.edf"),
    ("S001/S001R04.edf", "S001R04_left_right_mi.edf"),
    ("S001/S001R06.edf", "S001R06_fists_feet_mi.edf"),
    ("S002/S002R04.edf", "S002R04_s002_left_right_mi.edf"),
    ("S003/S003R04.edf", "S003R04_s003_left_right_mi.edf"),
]


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Neuromap-compatible EEG recordings to: {out_dir}\n")

    for remote_rel, local_name in DATASETS:
        dest = out_dir / local_name
        if dest.is_file() and dest.stat().st_size > 10_000:
            print(f"  [SKIP] {local_name} (already exists, {dest.stat().st_size / 1e6:.2f} MB)")
            continue
        url = f"{BASE_URL}/{remote_rel}"
        print(f"  [GET ] {url} -> {local_name}")
        urllib.request.urlretrieve(url, dest)
        print(f"         Saved ({dest.stat().st_size / 1e6:.2f} MB)")

    print("\nDone! Open any .edf file in Neuromap via 'Open EEG File' or drag & drop.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
