"""Small formatting helpers."""
from __future__ import annotations


def fmt_time(t: float) -> str:
    """Seconds -> SRT timestamp (HH:MM:SS,mmm)."""
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def fmt_dur(sec: float) -> str:
    """Seconds -> human-friendly duration, e.g. '2m 05s'."""
    m, s = divmod(int(round(sec)), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"
