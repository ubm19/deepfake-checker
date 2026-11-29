"""בדיקות לשכבת התוכן: קריאת קובץ הקול והעברתו למודל התמלול. בלי להוריד שום מודל."""
import math
import struct
import wave

import pytest

np = pytest.importorskip("numpy")

from checker import check_content  # noqa: E402
from checker.types import Media  # noqa: E402


def _write_wav(path, seconds=0.5, rate=16000):
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        samples = (int(12000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(n))
        wav.writeframes(b"".join(struct.pack("<h", s) for s in samples))
    return n


def test_load_wav_returns_float_array(tmp_path):
    path = tmp_path / "a.wav"
    n = _write_wav(path)
    audio = check_content._load_wav(str(path))
    assert audio.dtype == np.float32
    assert len(audio) == n
    assert -1.0 <= audio.min() < 0 < audio.max() <= 1.0


class FakeSegment:
    def __init__(self, text):
        self.text = text


class FakeModel:
    """מתחזה למודל התמלול ובודק שהוא מקבל מערך ולא נתיב לקובץ."""

    def __init__(self, text):
        self.text = text
        self.got = None

    def transcribe(self, audio, **kwargs):
        self.got = audio
        return [FakeSegment(self.text)], None


def test_check_passes_array_to_model(tmp_path, monkeypatch):
    path = tmp_path / "a.wav"
    _write_wav(path)
    fake = FakeModel("השקיעו עכשיו בביטקוין ולחצו על הקישור")
    monkeypatch.setattr(check_content, "_model", fake)

    result = check_content.check(Media(video_path="x.mp4", workdir=str(tmp_path), audio_path=str(path)))

    assert isinstance(fake.got, np.ndarray)
    assert result.error is None
    assert result.fake_score >= 0.6
    assert "הונאה" in result.reasons[0]


def test_check_reports_transcription_failure(tmp_path, monkeypatch):
    class Broken:
        def transcribe(self, audio, **kwargs):
            raise RuntimeError("boom")

    path = tmp_path / "a.wav"
    _write_wav(path)
    monkeypatch.setattr(check_content, "_model", Broken())
    result = check_content.check(Media(video_path="x.mp4", workdir=str(tmp_path), audio_path=str(path)))
    assert result.fake_score is None and result.error
