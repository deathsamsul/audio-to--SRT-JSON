"""Download options shown after generation."""
from __future__ import annotations

import os
import zipfile

from . import env


def make_zip(paths: list[str], zip_path: str) -> str:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, arcname=os.path.basename(p))
    return zip_path


def offer_downloads(files: dict[str, str], mode: str = "menu") -> None:
    """files = {'srt': path, 'json': path, 'zip': path}.

    mode: 'menu' (buttons on Colab, links on Kaggle), 'srt' | 'json' | 'zip' (download that
    file right away), or 'none'.
    """
    if mode == "none":
        return
    where = env.platform()
    if mode in files:
        _download_now(files[mode], where)
    elif where == "colab":
        _colab_menu(files)
    else:
        _link_menu(files)


def _print_paths(files: dict[str, str]) -> None:
    for label, path in files.items():
        print(f"  {label.upper():<5} {path}")


def _download_now(path: str, where: str) -> None:
    if where == "colab":
        from google.colab import files as colab_files
        colab_files.download(path)
    else:
        _link_menu({os.path.splitext(path)[1].lstrip(".") or "file": path})


def _colab_menu(files: dict[str, str]) -> None:
    try:
        import ipywidgets as widgets
        from google.colab import files as colab_files
        from IPython.display import display
    except ImportError:
        return _print_paths(files)

    out = widgets.Output()

    def button(label: str, path: str):
        b = widgets.Button(description=f"Download {label.upper()}", icon="download",
                           layout=widgets.Layout(width="auto"))

        def on_click(_):
            with out:  # the download trigger must render inside an output area
                colab_files.download(path)

        b.on_click(on_click)
        return b

    print("Download options:")
    display(widgets.HBox([button(k, p) for k, p in files.items()]), out)


def _link_menu(files: dict[str, str]) -> None:
    print("Saved files:")
    _print_paths(files)
    try:
        from IPython.display import FileLink, display
    except ImportError:
        return
    for label, path in files.items():
        display(FileLink(os.path.relpath(path), result_html_prefix=f"{label.upper()}: "))
