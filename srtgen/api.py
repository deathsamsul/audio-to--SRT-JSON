"""Public API: upload_audio() in the first cell, generate() in the second."""
from __future__ import annotations

import os
import time
from dataclasses import fields

from . import audio, env, transcribe as tr
from .config import Config
from .download import make_zip, offer_downloads
from .utils import fmt_dur
from .writers import write_json, write_srt

_DOWNLOAD_MODES = ("menu", "none", "srt", "json", "zip")
_state: dict = {"audio": None}


def _set_audio(path: str) -> None:
    _state["audio"] = path
    print(f"Upload complete. Audio ready: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def upload_audio(path: str | None = None) -> str | None:
    """Select the audio: upload dialog on Colab, upload button on Kaggle, or pass a path.

    On Kaggle the file arrives after you pick it: wait for 'Audio ready', then run generate().
    """
    env.prepare_runtime()
    chosen = audio.pick_audio(path, on_ready=_set_audio)
    if chosen:
        _set_audio(chosen)
    return chosen


def generate(audio_path: str | None = None, download: str = "menu", **options) -> dict[str, str]:
    """Transcribe the selected audio and write <name>.srt + <name>.json (+ a zip of both).

    download: 'menu' (default), 'srt' | 'json' | 'zip' (download immediately), or 'none'.
    options : any Config field, e.g. generate(language="bn", model_size="large-v3-turbo").
    Returns {'srt': path, 'json': path, 'zip': path}.
    """
    t_start = time.perf_counter()

    # Fail fast on bad input, before any slow work.
    path = audio_path or _state["audio"]
    if not path:
        raise RuntimeError("No audio yet - run upload_audio() and wait for 'Audio ready', "
                           "or pass audio_path=...")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    if download not in _DOWNLOAD_MODES:
        raise ValueError(f"download must be one of {_DOWNLOAD_MODES}, got {download!r}")
    valid = {f.name for f in fields(Config)}
    if set(options) - valid:
        raise TypeError(f"Unknown option(s) {sorted(set(options) - valid)}. Valid: {sorted(valid)}")
    cfg = Config(**options)
    out_dir = cfg.out_dir or env.default_out_dir()
    os.makedirs(out_dir, exist_ok=True)

    env.prepare_runtime()

    t0 = time.perf_counter()
    model = tr.load_model(cfg)
    t_load = time.perf_counter() - t0
    print(f"Model loaded in {fmt_dur(t_load)}")

    t0 = time.perf_counter()
    samples = audio.decode(path)
    audio_sec = len(samples) / audio.SAMPLE_RATE
    t_decode = time.perf_counter() - t0
    print(f"Loaded {audio_sec:.1f}s of audio in {fmt_dur(t_decode)}")

    t0 = time.perf_counter()
    transcript = tr.transcribe(model, samples, cfg)
    t_transcribe = time.perf_counter() - t0

    if transcript.warnings:
        print(f"\nWarnings ({len(transcript.warnings)}):")
        for w in transcript.warnings:
            print(f"  - {w}")

    t0 = time.perf_counter()
    stem = os.path.splitext(os.path.basename(path))[0]
    files = {"srt": os.path.join(out_dir, f"{stem}.srt"),
             "json": os.path.join(out_dir, f"{stem}.json")}
    write_srt(transcript.cues, files["srt"])
    write_json(transcript, path, cfg, files["json"])
    files["zip"] = make_zip(list(files.values()), os.path.join(out_dir, f"{stem}_subtitles.zip"))
    t_write = time.perf_counter() - t0

    print(f"\nSaved: {files['srt']}  ({len(transcript.cues)} subtitles)")
    print(f"Saved: {files['json']}  ({len(transcript.segments)} segments)")
    _print_time_report(t_load, t_decode, t_transcribe, t_write,
                       time.perf_counter() - t_start, audio_sec)

    offer_downloads(files, download)
    return files


def _print_time_report(t_load, t_decode, t_transcribe, t_write, t_total, audio_sec) -> None:
    print("\n" + "=" * 40 + "\nTIME REPORT\n" + "=" * 40)
    print(f"{'Model load':<24}{fmt_dur(t_load):>14}")
    print(f"{'Audio decode (ffmpeg)':<24}{fmt_dur(t_decode):>14}")
    print(f"{'Transcription':<24}{fmt_dur(t_transcribe):>14}")
    print(f"{'Write SRT + JSON':<24}{fmt_dur(t_write):>14}")
    print("-" * 40)
    print(f"{'TOTAL':<24}{fmt_dur(t_total):>14}")
    print(f"\nAudio length : {fmt_dur(audio_sec)}")
    print(f"Speed        : {audio_sec / max(t_transcribe, 1e-9):.1f}x real-time (transcription only)")
