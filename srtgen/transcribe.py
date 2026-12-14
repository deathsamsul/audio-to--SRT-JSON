"""Whisper transcription and subtitle-cue building."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .config import Config
from .utils import fmt_dur, fmt_time


@dataclass
class Transcript:
    language: str
    language_probability: float
    duration: float
    segments: list[dict]
    cues: list[dict]
    warnings: list[str] = field(default_factory=list)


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


def clean(text: str) -> str:
    """Remove replacement characters and strip surrounding whitespace."""
    return text.replace("\ufffd", "").strip()


def check_segment(seg, words, prev_end: float | None) -> list[str]:
    """Return quality warnings for a segment (truncation, low word rate, large gap)."""
    warnings = []
    if "\ufffd" in seg.text:
        warnings.append(f"[{fmt_time(seg.start)}] Replacement character (\\ufffd) in segment; text may be truncated.")
    dur = seg.end - seg.start
    n_words = len(words or [])
    if dur >= 5 and n_words < dur / 2:
        warnings.append(f"[{fmt_time(seg.start)}] Low word count ({n_words} words in {dur:.1f}s); speech may be missing.")
    if prev_end is not None and seg.start - prev_end > 5:
        warnings.append(f"[{fmt_time(seg.start)}] Gap of {seg.start - prev_end:.1f}s since previous segment.")
    return warnings


def split_words(words, cfg: Config) -> list[dict]:
    """Group one segment's words into subtitle cues (length / duration / gap rules)."""
    cues, cur = [], []

    def flush():
        text = clean("".join(w.word for w in cur))
        if text:
            cues.append({"start": cur[0].start, "end": cur[-1].end, "text": text})
        cur.clear()

    for w in words:
        if not clean(w.word):
            continue
        if cur and (
            len(("".join(x.word for x in cur) + w.word).replace("\ufffd", "")) > cfg.max_chars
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
        condition_on_previous_text=cfg.condition_on_previous_text,
        no_speech_threshold=cfg.no_speech_threshold,
        log_prob_threshold=cfg.log_prob_threshold,
        language_detection_segments=cfg.language_detection_segments,
        language_detection_threshold=cfg.language_detection_threshold,
    )
    print(f"Language: {info.language} (prob {info.language_probability:.2f}), "
          f"duration: {info.duration:.1f}s\n")

    warnings = []
    if info.language_probability < cfg.language_detection_threshold:
        warnings.append(
            f"Low language confidence ({info.language}={info.language_probability:.2f} < "
            f"{cfg.language_detection_threshold:.2f}); pass language=... if wrong."
        )

    segments, cues = [], []
    prev_end = None
    for seg in seg_iter:
        words = [w for w in (seg.words or []) if clean(w.word)]
        warnings.extend(check_segment(seg, words, prev_end))
        prev_end = seg.end

        text = clean(seg.text)
        pct = min(100.0, seg.end / max(info.duration, 1e-9) * 100)
        print(f"[{fmt_time(seg.start)}] ({pct:3.0f}% | {fmt_dur(time.perf_counter() - t0)}) {text}")

        segments.append({
            "id": seg.id,
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": text,
            "words": [{"word": clean(w.word),
                       "start": round(w.start, 3),
                       "end": round(w.end, 3),
                       "probability": round(w.probability, 3)} for w in words],
        })
        if words:
            cues.extend(split_words(words, cfg))
        elif text:  # no word timings for this segment: keep its text as one cue
            cues.append({"start": seg.start, "end": seg.end, "text": text})

    return Transcript(info.language, info.language_probability, info.duration, segments, cues, warnings)
