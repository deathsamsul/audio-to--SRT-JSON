# srtgen

Audio/video → **SRT + JSON** with faster-whisper. Two calls, works on Colab and Kaggle.

```python
# Cell 1
from srtgen import upload_audio, generate
upload_audio()

# Cell 2
generate()
```

## Install (once per session)

Push this repo to GitHub, then open `srtgen_two_cells.ipynb` in Colab or Kaggle. Its setup cell
clones the latest code, so every `git push` is picked up on the next run.

| Where | How |
|---|---|
| Colab | open `https://colab.research.google.com/github/YOUR_USER/srtgen/blob/main/srtgen_two_cells.ipynb`, set `GITHUB_REPO` in the setup cell, run it |
| Kaggle | File > Import Notebook > upload `srtgen_two_cells.ipynb`, turn on **GPU** and **Internet**, set `GITHUB_REPO`, run the setup cell |
| Any platform | `!pip install -q git+https://github.com/YOUR_USER/srtgen` |
| Private repo | add a `GITHUB_TOKEN` secret (Colab: key icon; Kaggle: Add-ons > Secrets) with read access to the repo |

Missing dependencies (faster-whisper, and cuBLAS/cuDNN when a GPU is present) are installed
automatically on the first call, and the CUDA libraries are preloaded for you. Kaggle needs
**Internet: On** (GitHub clone + model download) and a **GPU** accelerator.

## What each call does

- `upload_audio(path=None)`
  - Colab: opens the upload dialog (for big files, mount Drive and pass `path=`).
  - Kaggle: shows an upload button. Pick the file, wait for `Audio ready`, then run `generate()`.
    Very large files may not go through the button: add them as a dataset and pass the path.
  - Any platform: `upload_audio("/path/to/file.mp3")`.
- `generate(audio_path=None, download="menu", **options)`
  - Writes `<name>.srt`, `<name>.json` and `<name>_subtitles.zip` to `/kaggle/working` or `/content/output`.
  - `download`: `"menu"` (buttons on Colab, links on Kaggle), `"srt"` / `"json"` / `"zip"` (download immediately), `"none"`.
  - `options` are any field of `Config`:

```python
generate(language="bn", model_size="large-v3-turbo", max_chars=36, download="zip")
```

| Option | Default | Meaning |
|---|---|---|
| `model_size` | `large-v3` | `large-v3-turbo` / `medium` are faster |
| `language` | `None` | auto-detect, or `"bn"`, `"hi"`, `"en"`, `"ml"` |
| `task` | `transcribe` | `translate` outputs English |
| `chunk_length` | `30` | try `10` if lines get cut off |
| `max_chars` / `max_dur` / `max_gap` | `42` / `6.0` / `0.8` | subtitle line rules |
| `out_dir` | auto | output folder |

## Layout

```
srtgen/
  api.py         upload_audio(), generate()
  config.py      Config dataclass (all options)
  env.py         platform detection, dependency install, CUDA preload
  audio.py       upload / auto-detect, ffmpeg decode
  transcribe.py  model loading, Whisper run, subtitle cue splitting
  writers.py     SRT + JSON output
  download.py    zip + download buttons/links
  utils.py       time formatting
tests/           pytest suite (no GPU or model download needed)
```
