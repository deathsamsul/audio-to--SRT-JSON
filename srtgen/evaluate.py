"""Evaluate a generated SRT against a reference SRT (WER, CER, per-window coverage)."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from .utils import fmt_time

_TS_RE = re.compile(
    r"(\d+):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


def _to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _parse_srt(path: str) -> list[tuple[float, float, str]]:
    with open(path, encoding="utf-8-sig") as f:
        raw = f.read().replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []
    cues = []
    for block in re.split(r"\n\s*\n", raw):
        lines = block.splitlines()
        for i, line in enumerate(lines):
            m = _TS_RE.search(line)
            if m:
                start = _to_sec(*m.groups()[:4])
                end = _to_sec(*m.groups()[4:])
                text = _TAG_RE.sub("", " ".join(lines[i + 1 :])).strip()
                if text:
                    cues.append((start, end, text))
                break
    return cues


def _normalize(text: str) -> list[str]:
    """Unicode-safe word tokenization across scripts (Latin, Indic, etc.)."""
    text = unicodedata.normalize("NFC", text).lower()
    out = []
    for ch in text:
        if ch in ("'", "\u2019"):
            continue
        out.append(" " if unicodedata.category(ch).startswith("P") else ch)
    return "".join(out).split()


def _edit_distance(a, b) -> int:
    """Levenshtein edit distance between two sequences."""
    if a == b:
        return 0
    start = 0
    la, lb = len(a), len(b)
    while start < la and start < lb and a[start] == b[start]:
        start += 1
    while la > start and lb > start and a[la - 1] == b[lb - 1]:
        la -= 1
        lb -= 1
    a, b = a[start:la], b[start:lb]
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for ca in a:
        cur = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] if ca == cb else 1 + min(prev[j - 1], prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def evaluate(reference_srt: str, generated_srt: str, window: float = 30) -> dict[str, float]:
    """Compare generated_srt to reference_srt; print WER, CER, and per-window capture."""
    if window <= 0:
        raise ValueError(f"window must be positive, got {window!r}")

    ref_cues = _parse_srt(reference_srt)
    gen_cues = _parse_srt(generated_srt)

    ref_words: list[str] = []
    gen_words: list[str] = []
    ref_win: dict[int, int] = defaultdict(int)
    gen_win: dict[int, int] = defaultdict(int)

    for start, end, text in ref_cues:
        ws = _normalize(text)
        ref_words.extend(ws)
        ref_win[max(0, int(((start + end) / 2) // window))] += len(ws)
    for start, end, text in gen_cues:
        ws = _normalize(text)
        gen_words.extend(ws)
        gen_win[max(0, int(((start + end) / 2) // window))] += len(ws)

    ref_str = " ".join(ref_words)
    gen_str = " ".join(gen_words)

    wer = _edit_distance(ref_words, gen_words) / len(ref_words) if ref_words else (0.0 if not gen_words else 1.0)
    cer = _edit_distance(ref_str, gen_str) / len(ref_str) if ref_str else (0.0 if not gen_str else 1.0)
    words_captured = len(gen_words) / len(ref_words) if ref_words else (1.0 if not gen_words else 0.0)

    print(f"WER            : {wer:.1%}")
    print(f"CER            : {cer:.1%}")
    print(f"Words captured : {words_captured:.1%} ({len(gen_words)}/{len(ref_words)})")

    windows = sorted(set(ref_win) | set(gen_win))
    if windows:
        print(f"\nWords captured per {window:g}s window:")
        for w in windows:
            r_cnt, g_cnt = ref_win[w], gen_win[w]
            t0 = fmt_time(w * window).split(",")[0]
            t1 = fmt_time((w + 1) * window).split(",")[0]
            if r_cnt:
                ratio = g_cnt / r_cnt
                flag = "  [LOW <70%]" if ratio < 0.70 else ""
                print(f"  [{t0} - {t1}] {g_cnt:>3}/{r_cnt:<3} ({ratio:5.1%}){flag}")
            else:
                print(f"  [{t0} - {t1}] {g_cnt:>3}/0   (extra)")

    return {"words_captured": words_captured, "wer": wer, "cer": cer}
