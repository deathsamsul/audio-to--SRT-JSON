"""All tunables in one place. Any field can be passed to generate() as a keyword."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Config:
    model_size: str = "large-v3"      # faster: "large-v3-turbo" or "medium"
    language: str | None = None       # None = auto-detect, or "bn", "hi", "en", "ml"
    task: str = "transcribe"          # "translate" = output English
    chunk_length: int = 30            # seconds per Whisper window; try 10 if lines get cut off
    beam_size: int = 5
    vad_filter: bool = True
    min_silence_ms: int = 500
    # subtitle line rules
    max_chars: int = 42
    max_dur: float = 6.0
    max_gap: float = 0.8
    # None -> /kaggle/working, /content/output or ./output depending on platform
    out_dir: str | None = None
