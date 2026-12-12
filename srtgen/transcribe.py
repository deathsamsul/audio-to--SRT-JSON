"""Whisper transcription and subtitle-cue building."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .config import Config
from .utils import fmt_dur, fmt_time


@dataclass
class Transcript:
    language: str
    language_probability: float
    duration: float
    segments: list[dict]
    cues: list[dict]


def load_model(cfg: Config):
    """Load faster-whisper on GPU if available (best supported precision), else CPU int8."""
    import ctranslate2
    from faster_whisper import WhisperModel

    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    supported = ctranslate2.get_supported_compute_types(device)
    prefs = ("float16", "int8_float16", "float32") if device == "cuda" else ("int8", "float32")
    compute_type = next((c for c in prefs if c in supported), "default")

    print(f"Device: {device}, compute_type: {compute_type}")
    if device == "cpu":
        print("Warning: no GPU found - large models are slow on CPU. "
              "Enable a GPU runtime, or pass model_size='medium'.")
    return WhisperModel(cfg.model_size, device=device, compute_type=compute_type)


def split_words(words, cfg: Config) -> list[dict]:
    """Group one segment's words into subtitle cues (length / duration / gap rules)."""
    cues, cur = [], []

    def flush():
        text = "".join(w.word for w in cur).strip()
        if text:
            cues.append({"start": cur[0].start, "end": cur[-1].end, "text": text})
        cur.clear()

    for w in words:
        if cur and (
            len("".join(x.word for x in cur) + w.word) > cfg.max_chars
            or w.end - cur[0].start > cfg.max_dur
            or w.start - cur[-1].end > cfg.max_gap
        ):
            flush()
        cur.append(w)
    flush()
    return cues


def transcribe(model, audio, cfg: Config) -> Transcript:
    t0 = time.perf_counter()
    seg_iter, info = model.transcribe(
        audio,
        language=cfg.language,
        task=cfg.task,
        beam_size=cfg.beam_size,
        vad_filter=cfg.vad_filter,
        vad_parameters=dict(min_silence_duration_ms=cfg.min_silence_ms),
        word_timestamps=True,
        chunk_length=cfg.chunk_length,
    )
    print(f"Language: {info.language} (prob {info.language_probability:.2f}), "
          f"duration: {info.duration:.1f}s\n")

    segments, cues = [], []
    for seg in seg_iter:
        text = seg.text.strip()
        words = seg.words or []
        pct = min(100.0, seg.end / max(info.duration, 1e-9) * 100)
        print(f"[{fmt_time(seg.start)}] ({pct:3.0f}% | {fmt_dur(time.perf_counter() - t0)}) {text}")

        segments.append({
            "id": seg.id,
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": text,
            "words": [{"word": w.word.strip(),
                       "start": round(w.start, 3),
                       "end": round(w.end, 3),
                       "probability": round(w.probability, 3)} for w in words],
        })
        if words:
            cues.extend(split_words(words, cfg))
        elif text:  # no word timings for this segment: keep its text as one cue
            cues.append({"start": seg.start, "end": seg.end, "text": text})

    return Transcript(info.language, info.language_probability, info.duration, segments, cues)
