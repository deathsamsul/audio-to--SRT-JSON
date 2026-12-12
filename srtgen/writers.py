"""SRT and JSON writers."""
from __future__ import annotations

import json
import os

from .config import Config
from .transcribe import Transcript
from .utils import fmt_time


def write_srt(cues: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for i, c in enumerate(cues, 1):
            f.write(f"{i}\n{fmt_time(c['start'])} --> {fmt_time(c['end'])}\n{c['text']}\n\n")


def write_json(tr: Transcript, audio_path: str, cfg: Config, path: str) -> None:
    data = {
        "audio_file": os.path.basename(audio_path),
        "model": cfg.model_size,
        "task": cfg.task,
        "language": tr.language,
        "language_probability": round(tr.language_probability, 4),
        "duration": round(tr.duration, 3),
        "text": " ".join(s["text"] for s in tr.segments),
        "segments": tr.segments,
        "subtitles": [{"index": i, "start": round(c["start"], 3),
                       "end": round(c["end"], 3), "text": c["text"]}
                      for i, c in enumerate(tr.cues, 1)],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
