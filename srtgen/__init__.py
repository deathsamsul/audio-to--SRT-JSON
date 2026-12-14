"""srtgen - audio -> SRT + JSON (faster-whisper), built for Colab and Kaggle.

    from srtgen import upload_audio, generate
    upload_audio()      # cell 1
    generate()          # cell 2
"""
from .api import generate, upload_audio
from .config import Config
from .evaluate import evaluate

__all__ = ["upload_audio", "generate", "Config", "evaluate"]
__version__ = "1.1.0"
