"""Shared bits for the Phase 5 scripts: import path, UTF-8 console, friendly errors."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for _stream in (sys.stdout, sys.stderr):  # Windows consoles choke on non-ASCII titles otherwise
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
