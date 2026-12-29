"""Neuromap - Root Application Launcher."""

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent
_src = _root / "src"
for _cand in (_src, _root):
    _cand_str = str(_cand)
    if _cand.is_dir() and _cand_str not in sys.path:
        sys.path.insert(0, _cand_str)

from main import main

if __name__ == "__main__":
    main()
