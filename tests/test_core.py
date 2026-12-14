import json
import os
from datetime import datetime
import shutil
import subprocess
import types
import zipfile

import pytest

import srtgen
from srtgen import api, audio, download, env, transcribe as tr
from srtgen.config import Config
from srtgen.utils import fmt_dur, fmt_time
from srtgen.writers import write_srt


def W(word, start, end):
    return types.SimpleNamespace(word=word, start=start, end=end, probability=0.9)


def test_fmt():
    assert fmt_time(3723.456) == "01:02:03,456"
    assert fmt_dur(125) == "2m 05s" and fmt_dur(9) == "9s"


def test_split_words_rules():
    cfg = Config(max_chars=10, max_dur=6.0, max_gap=0.8)
    # char limit
    words = [W(" hello", 0, .4), W(" world", .4, .8), W(" again", .8, 1.2)]
    texts = [c["text"] for c in tr.split_words(words, cfg)]
    assert texts == ["hello", "world", "again"]
    # gap limit
    cfg = Config(max_chars=99)
    words = [W(" a", 0, 1), W(" b", 1.1, 2), W(" c", 3.5, 4)]
    assert [c["text"] for c in tr.split_words(words, cfg)] == ["a b", "c"]
    # duration limit
    cfg = Config(max_chars=99, max_dur=2.0)
    words = [W(" a", 0, 1), W(" b", 1, 2.5), W(" c", 2.5, 3)]
    assert [c["text"] for c in tr.split_words(words, cfg)] == ["a", "b c"]
    assert tr.split_words([], cfg) == []


def test_write_srt(tmp_path):
    p = tmp_path / "x.srt"
    write_srt([{"start": 0, "end": 1.5, "text": "hi"}, {"start": 2, "end": 3, "text": "yo"}], str(p))
    assert p.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,500\nhi\n\n2\n00:00:02,000 --> 00:00:03,000\nyo\n\n")


def test_pick_audio_path(tmp_path):
    f = tmp_path / "a.mp3"
    f.write_bytes(b"x")
    assert audio.pick_audio(str(f)) == str(f)
    with pytest.raises(FileNotFoundError):
        audio.pick_audio(str(tmp_path / "missing.mp3"))


def test_scan_and_choose(tmp_path, monkeypatch, capsys):
    (tmp_path / "b.wav").write_bytes(b"x")
    (tmp_path / "a.mp3").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    monkeypatch.setattr(env, "platform", lambda: "local")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: (_ for _ in ()).throw(EOFError()))
    assert audio.pick_audio().endswith("a.mp3")          # EOF -> first
    monkeypatch.setattr("builtins.input", lambda _: "2")
    assert audio.pick_audio().endswith("b.wav")
    (tmp_path / "empty").mkdir()
    monkeypatch.chdir(tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="No audio"):
        audio.pick_audio()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_decode(tmp_path):
    wav = tmp_path / "t.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    str(wav)], check=True)
    a = audio.decode(str(wav))
    assert a.dtype.name == "float32" and abs(len(a) / 16000 - 2) < 0.05
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio")
    with pytest.raises(RuntimeError, match="ffmpeg could not read"):
        audio.decode(str(bad))


class FakeModel:
    def transcribe(self, audio, **kw):
        assert kw["chunk_length"] == 10 and kw["word_timestamps"]
        assert kw["language"] is None
        assert kw["condition_on_previous_text"] is False
        assert kw["no_speech_threshold"] is None
        assert kw["log_prob_threshold"] is None
        assert kw["language_detection_segments"] == 4
        assert kw["language_detection_threshold"] == 0.7
        segs = [
            types.SimpleNamespace(id=1, start=0.0, end=2.0, text=" নমস্কার বন্ধুরা ",
                                  words=[W(" নমস্কার", 0, 1), W(" বন্ধুরা", 1, 2)]),
            types.SimpleNamespace(id=2, start=2.0, end=4.0, text=" no words here ", words=None),
        ]
        info = types.SimpleNamespace(language="bn", language_probability=0.98765, duration=4.0)
        return iter(segs), info


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    wav = tmp_path / "ক্লিপ.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=1", str(wav)],
                   check=True)
    monkeypatch.setattr(env, "prepare_runtime", lambda: None)
    monkeypatch.setattr(tr, "load_model", lambda cfg: FakeModel())
    return wav, tmp_path / "out"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_generate_end_to_end(pipeline, capsys):
    wav, out = pipeline
    srtgen.upload_audio(str(wav))
    files = srtgen.generate(download="none", out_dir=str(out))
    assert set(files) == {"srt", "json", "zip"}
    srt = open(files["srt"], encoding="utf-8").read()
    assert "নমস্কার বন্ধুরা" in srt and "no words here" in srt   # word-less segment kept
    data = json.load(open(files["json"], encoding="utf-8"))
    assert list(data) == ["audio_file", "model", "task", "language", "language_probability",
                          "duration", "text", "segments", "subtitles"]
    assert data["language_probability"] == 0.9877 and len(data["subtitles"]) == 2
    with zipfile.ZipFile(files["zip"]) as z:
        assert sorted(z.namelist()) == sorted(
            [os.path.basename(files["srt"]), os.path.basename(files["json"])])
    assert "TIME REPORT" in capsys.readouterr().out


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_generate_menu_outside_notebook_does_not_crash(pipeline):
    wav, out = pipeline
    api.generate(str(wav), out_dir=str(out))            # default download="menu" on 'local'


def test_generate_fails_fast(tmp_path, monkeypatch):
    api._state["audio"] = None
    with pytest.raises(RuntimeError, match="upload_audio"):
        api.generate()
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    with pytest.raises(ValueError, match="download"):
        api.generate(str(f), download="everything")
    with pytest.raises(TypeError, match="Unknown option"):
        api.generate(str(f), modle_size="medium")


def test_offer_downloads_now_local(tmp_path, capsys):
    p = tmp_path / "x.srt"
    p.write_text("x")
    download.offer_downloads({"srt": str(p)}, "srt")
    assert str(p) in capsys.readouterr().out


def test_first_upload_handles_both_widget_versions():
    assert audio._first_upload({"a.mp3": {"content": b"x"}}) == ("a.mp3", b"x")
    assert audio._first_upload(({"name": "b.wav", "content": memoryview(b"y")},))[0] == "b.wav"


def test_kaggle_upload_button(tmp_path, monkeypatch, capsys):
    widgets = pytest.importorskip("ipywidgets")
    shown = []
    monkeypatch.setattr("IPython.display.display", lambda *objs: shown.extend(objs))
    monkeypatch.setattr(env, "platform", lambda: "kaggle")
    monkeypatch.setattr(env, "prepare_runtime", lambda: None)
    monkeypatch.setattr(audio, "WIDGET_DIR", str(tmp_path / "up"))
    attached = tmp_path / "old.mp3"
    attached.write_bytes(b"x")
    monkeypatch.setattr(audio, "_iter_media", lambda dirs: iter([str(attached)]))
    api._state["audio"] = None

    assert api.upload_audio() is None                      # async: nothing yet
    assert "old.mp3" in capsys.readouterr().out            # attached file offered as an alternative
    with pytest.raises(RuntimeError, match="Audio ready"):
        api.generate()                                     # clear message if run too early

    uploader = next(o for o in shown if isinstance(o, widgets.FileUpload))
    uploader.value = ({"name": "ক্লিপ.mp3", "type": "audio/mpeg", "size": 3,
                       "content": memoryview(b"abc"), "last_modified": datetime.now()},)
    saved = api._state["audio"]
    assert saved.endswith("ক্লিপ.mp3") and open(saved, "rb").read() == b"abc"


def test_config_defaults_and_version():
    assert srtgen.__version__ == "1.1.0"
    cfg = Config()
    assert cfg.language is None
    assert cfg.chunk_length == 10
    assert cfg.condition_on_previous_text is False
    assert cfg.no_speech_threshold is None
    assert cfg.log_prob_threshold is None
    assert cfg.language_detection_segments == 4
    assert cfg.language_detection_threshold == 0.7
    assert cfg.model_size == "large-v3" and cfg.task == "transcribe" and cfg.beam_size == 5


def test_clean_and_transcribe_cleaning():
    assert tr.clean("  নমস্কা\ufffdর  ") == "নমস্কার"
    assert tr.clean(" \ufffd ") == ""
    assert tr.clean("  hi\ufffd there ") == "hi there"

    class DirtyModel:
        def transcribe(self, audio, **kw):
            segs = [
                types.SimpleNamespace(
                    id=1, start=0.0, end=2.0, text=" হ্যালো\ufffd বন্ধু ",
                    words=[W(" হ্যালো\ufffd", 0.0, 0.8), W(" \ufffd", 0.8, 1.0), W(" বন্ধু", 1.0, 2.0)],
                ),
                types.SimpleNamespace(id=2, start=2.0, end=4.0, text=" fallback\ufffd cue ", words=None),
            ]
            info = types.SimpleNamespace(language="bn", language_probability=0.95, duration=4.0)
            return iter(segs), info

    res = tr.transcribe(DirtyModel(), None, Config())
    assert res.segments[0]["text"] == "হ্যালো বন্ধু"
    assert [w["word"] for w in res.segments[0]["words"]] == ["হ্যালো", "বন্ধু"]
    assert [c["text"] for c in res.cues] == ["হ্যালো বন্ধু", "fallback cue"]
    assert any("Replacement character" in w for w in res.warnings)


def test_check_segment():
    ok = types.SimpleNamespace(start=0.0, end=4.0, text="ঠিক আছে")
    assert tr.check_segment(ok, [W("ঠিক", 0, 1)], prev_end=None) == []
    assert tr.check_segment(ok, [W("ঠিক", 0, 1)], prev_end=0.0) == []

    # replacement character
    bad_char = types.SimpleNamespace(start=0.0, end=2.0, text="কথা\ufffd")
    assert len(tr.check_segment(bad_char, [W("কথা", 0, 2)], prev_end=0.0)) == 1

    # duration >= 5s with fewer than duration/2 words
    sparse = types.SimpleNamespace(start=1.0, end=7.0, text="এক দুই")
    assert len(tr.check_segment(sparse, [W("এক", 1, 2), W("দুই", 2, 3)], prev_end=0.0)) == 1
    assert tr.check_segment(sparse, [W("a", 1, 2), W("b", 2, 3), W("c", 3, 4)], prev_end=0.0) == []

    # gap > 5s since previous segment
    gapped = types.SimpleNamespace(start=12.0, end=14.0, text="পরে")
    assert len(tr.check_segment(gapped, [W("পরে", 12, 14)], prev_end=6.0)) == 1
    assert tr.check_segment(gapped, [W("পরে", 12, 14)], prev_end=7.0) == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg missing")
def test_low_confidence_language_warning(pipeline, monkeypatch, capsys):
    wav, out = pipeline

    class LowProbModel:
        def transcribe(self, audio, **kw):
            segs = [types.SimpleNamespace(id=1, start=0.0, end=1.0, text="হ্যালো", words=[W(" হ্যালো", 0, 1)])]
            info = types.SimpleNamespace(language="hi", language_probability=0.45, duration=1.0)
            return iter(segs), info

    monkeypatch.setattr(tr, "load_model", lambda cfg: LowProbModel())
    res = tr.transcribe(LowProbModel(), None, Config())
    assert any("pass language=... if wrong" in w for w in res.warnings)

    api.generate(str(wav), download="none", out_dir=str(out))
    captured = capsys.readouterr().out
    assert "pass language=... if wrong" in captured


def test_evaluate(tmp_path, capsys):
    ref = tmp_path / "ref.srt"
    gen = tmp_path / "gen.srt"

    write_srt([
        {"start": 1.0, "end": 5.0, "text": "নমস্কার, বন্ধুরা। কেমন আছেন?"},
        {"start": 31.0, "end": 35.0, "text": "আজকের ভিডিওতে স্বাগতম জানাই"},
    ], str(ref))

    # Perfect match (even without punctuation)
    write_srt([
        {"start": 1.0, "end": 5.0, "text": "নমস্কার বন্ধুরা কেমন আছেন"},
        {"start": 31.0, "end": 35.0, "text": "আজকের ভিডিওতে স্বাগতম জানাই"},
    ], str(gen))
    perfect = srtgen.evaluate(str(ref), str(gen))
    assert set(perfect) == {"words_captured", "wer", "cer"}
    assert perfect["wer"] == 0.0
    assert perfect["cer"] == 0.0
    assert perfect["words_captured"] == 1.0
    capsys.readouterr()

    # Second 30s window drops 3 of 4 words (25% < 70% flagged)
    write_srt([
        {"start": 1.0, "end": 5.0, "text": "নমস্কার বন্ধুরা কেমন আছেন"},
        {"start": 31.0, "end": 32.0, "text": "আজকের"},
    ], str(gen))
    partial = srtgen.evaluate(str(ref), str(gen), window=30)
    out = capsys.readouterr().out
    assert partial["words_captured"] == pytest.approx(5 / 8)
    assert partial["wer"] == pytest.approx(3 / 8)
    assert partial["cer"] > 0.0
    assert "WER" in out and "CER" in out and "<70%" in out
