"""Getting audio in (upload on Colab and Kaggle, folder scan locally) and decoding it."""
from __future__ import annotations

import os
import shutil
import subprocess
from itertools import islice

import numpy as np

from . import env

SAMPLE_RATE = 16_000
UPLOAD_DIR = "/content/uploads"        # Colab upload dialog
WIDGET_DIR = "/tmp/srtgen_uploads"      # Kaggle / generic upload button
MEDIA_EXTS = {".mp3", ".wav", ".m4a", ".mp4", ".mkv", ".flac", ".ogg",
              ".opus", ".aac", ".webm", ".mov", ".wma"}


def pick_audio(path: str | None = None, on_ready=None) -> str | None:
    """Select the audio to transcribe.

    - explicit `path` -> validated and returned (works anywhere, incl. Google Drive)
    - Colab           -> browser upload dialog (blocks until done), returns the saved path
    - Kaggle          -> shows an upload button; returns None now and calls `on_ready(path)`
                         once the file has arrived
    - local           -> finds audio/video files in the current folder
    """
    if path:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found: {path}")
        return os.path.abspath(path)

    where = env.platform()
    if where == "colab":
        return _colab_upload()
    if where == "kaggle":
        try:
            return _widget_upload(on_ready)
        except ImportError:  # no ipywidgets: fall back to files already attached to the notebook
            return _choose(list(islice(_iter_media(["/kaggle/input"]), 50)), where)
    return _choose(list(islice(_iter_media([os.getcwd()]), 50)), where)


def _iter_media(dirs):
    for d in dirs:
        for root, _, names in os.walk(d):
            for name in sorted(names):
                if os.path.splitext(name)[1].lower() in MEDIA_EXTS:
                    yield os.path.join(root, name)


def _colab_upload() -> str:
    from google.colab import files

    uploaded = files.upload()  # saves into the current directory
    if not uploaded:
        raise RuntimeError("No file was uploaded - run upload_audio() again and choose a file.")
    names = list(uploaded)
    if len(names) > 1:
        print(f"{len(names)} files uploaded - using the first: {names[0]}")
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    dest = os.path.join(UPLOAD_DIR, os.path.basename(names[0]))
    shutil.move(names[0], dest)
    return dest


def _widget_upload(on_ready) -> None:
    """Upload button (ipywidgets). The file arrives asynchronously, so on_ready(path) is called later."""
    import ipywidgets as widgets
    from IPython.display import display

    attached = list(islice(_iter_media(["/kaggle/input"]), 5))
    if attached:
        print("Audio already attached to this notebook - or just upload below:")
        for p in attached:
            print(f"  upload_audio({p!r})")

    uploader = widgets.FileUpload(accept=",".join(sorted(MEDIA_EXTS)), multiple=False,
                                  description="Choose audio")
    status = widgets.Output()

    def handle(change):
        with status:
            try:
                name, content = _first_upload(change["new"])
                os.makedirs(WIDGET_DIR, exist_ok=True)
                dest = os.path.join(WIDGET_DIR, os.path.basename(name))
                with open(dest, "wb") as f:
                    f.write(content)
                if on_ready:
                    on_ready(dest)
            except Exception as e:  # widget callbacks swallow errors; show them instead
                print(f"Upload failed: {e}\nFor large files, add the audio as a dataset "
                      "and pass its path: upload_audio('/kaggle/input/.../file.mp3')")

    uploader.observe(handle, names="value")
    display(uploader, status)


def _first_upload(value):
    """(name, bytes-like) of the first uploaded file; handles ipywidgets 7 and 8."""
    if isinstance(value, dict):  # ipywidgets 7: {name: {"content": bytes, ...}}
        name, item = next(iter(value.items()))
    else:                        # ipywidgets 8: ({"name": ..., "content": memoryview, ...},)
        item = value[0]
        name = item["name"]
    return name, item["content"]


def _choose(found: list[str], where: str) -> str:
    if not found:
        hint = ("Add your file with 'Add Input' (upload it as a dataset), then run this cell again."
                if where == "kaggle"
                else "Put an audio file in this folder or call upload_audio('path/to/file').")
        raise FileNotFoundError(f"No audio/video files found. {hint}")
    if len(found) == 1:
        return found[0]

    for i, p in enumerate(found, 1):
        print(f"  {i}. {p}")
    try:
        reply = input(f"Pick a file [1-{len(found)}] (Enter = 1): ").strip()
    except EOFError:  # non-interactive run (e.g. Kaggle "Save & Run All")
        reply = ""
    idx = int(reply) - 1 if reply.isdigit() and 1 <= int(reply) <= len(found) else 0
    return found[idx]


def decode(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio/video file to mono float32 at `sr` Hz."""
    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"],
            capture_output=True,
        )
        if proc.returncode:
            tail = proc.stderr.decode(errors="replace")[-500:]
            raise RuntimeError(f"ffmpeg could not read {os.path.basename(path)}:\n{tail}")
        audio = np.frombuffer(proc.stdout, np.int16).astype(np.float32) / 32768.0
    else:  # no ffmpeg binary: fall back to PyAV via faster-whisper
        from faster_whisper import decode_audio
        audio = decode_audio(path, sampling_rate=sr)

    if audio.size == 0:
        raise RuntimeError(f"No audio stream found in {os.path.basename(path)}.")
    return audio
