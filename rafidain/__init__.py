"""RAFIDAIN R7 — dual 7-DOF arm research station: spec → CAD → MuJoCo → learning → firmware."""
import sys as _sys

__version__ = "0.1.0"

# Windows consoles default to a legacy code page; reports use Ω, °, · and Arabic text.
for _s in (_sys.stdout, _sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover
        pass
