"""Platform detection and runtime preparation (dependencies + CUDA libraries)."""
from __future__ import annotations

import ctypes
import glob
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys

_ready = False


def platform() -> str:
    """'kaggle', 'colab' or 'local'."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working"):
        return "kaggle"
    try:
        import google.colab  # noqa: F401
        return "colab"
    except ImportError:
        return "local"


def default_out_dir() -> str:
    return {"kaggle": "/kaggle/working", "colab": "/content/output"}.get(
        platform(), os.path.abspath("output")
    )


def has_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def _importable(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def ensure_dependencies() -> None:
    """pip-install whatever is missing. CUDA libs are only fetched when a GPU is present."""
    need = []
    if not _importable("faster_whisper"):
        need.append("faster-whisper>=1.1.0")
    if not _importable("av"):
        need.append("av")
    if sys.platform.startswith("linux") and has_gpu():
        if not _importable("nvidia.cublas"):
            need.append("nvidia-cublas-cu12")
        if not _importable("nvidia.cudnn"):
            need.append("nvidia-cudnn-cu12")
    if not need:
        return

    print(f"Installing: {', '.join(need)} (can take a minute)...")
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *need],
        capture_output=True, text=True,
    )
    if proc.returncode:
        raise RuntimeError(f"pip install failed for {need}:\n{proc.stderr[-800:]}")
    importlib.invalidate_caches()


def preload_cuda_libs() -> list[str]:
    """Load pip-installed cuBLAS / cuDNN globally so ctranslate2 can find them."""
    patterns = (
        "nvidia/cublas/lib/libcublasLt.so*",  # Lt first, cublas depends on it
        "nvidia/cublas/lib/libcublas.so*",
        "nvidia/cudnn/lib/libcudnn*.so*",
    )
    loaded = []
    for root in dict.fromkeys(p for p in sys.path if p and os.path.isdir(p)):
        for pattern in patterns:
            for lib in sorted(glob.glob(os.path.join(root, pattern))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                    loaded.append(os.path.basename(lib))
                except OSError:
                    pass  # not loadable on this system; ctranslate2 may still find its own copy
    return loaded


def prepare_runtime() -> None:
    """Idempotent: install missing deps, then preload CUDA libs (before faster_whisper is imported)."""
    global _ready
    if _ready:
        return
    ensure_dependencies()
    if sys.platform.startswith("linux"):
        preload_cuda_libs()
    _ready = True
