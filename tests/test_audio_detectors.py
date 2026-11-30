"""בדיקות לגלאי הקול ולבדיקה שמריצה אותם. בלי אינטרנט ובלי מודלים אמיתיים."""
import math
import re
import struct
import wave
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from checker import audio_detectors, check_audio  # noqa: E402
from checker.audio_detectors import tropa, voiceguard  # noqa: E402
from checker.types import Media  # noqa: E402


@pytest.mark.parametrize("name", list(audio_detectors.DETECTORS))
def test_every_audio_detector_has_the_same_interface(name):
    module = audio_detectors.load(name)
    assert module.NAME and module.LICENSE and module.REQUIRES
    assert re.fullmatch(r"[0-9a-f]{40}", module.REVISION)
    assert callable(module.score)


# --- VoiceGuard: חלונות של 4 שניות, ממוצע של 30% החשודים ---

def test_voiceguard_windows():
    rng = np.random.default_rng(0)
    assert len(voiceguard.windows(rng.normal(size=10 * 16000))) == 3  # 0-4, 4-8, 8-10 שניות
    assert voiceguard.windows(np.zeros(10 * 16000)) == []  # שקט לא נבדק
    assert voiceguard.windows(rng.normal(size=8000)) == []  # חצי שנייה: קצר מדי
    clip = voiceguard.windows(rng.normal(3, 2, size=5 * 16000))[0]
    assert abs(clip.mean()) < 1e-3 and abs(clip.std() - 1) < 1e-3  # מנורמל


def test_voiceguard_fake_probability():
    assert voiceguard.fake_probability([2.0, 0.0]) > 0.85  # מקום 0 = מזויף
    assert voiceguard.fake_probability([0.0, 2.0]) < 0.15
    assert voiceguard.fake_probability([1.0, 1.0]) == pytest.approx(0.5)


def test_voiceguard_score_takes_the_most_suspicious_windows(monkeypatch):
    logits = iter([[0.0, 3.0], [3.0, 0.0], [0.0, 3.0]])

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input_values")]

        def run(self, outputs, feeds):
            assert feeds["input_values"].shape == (1, 4 * 16000)
            return [np.array([next(logits)])]

    monkeypatch.setattr(voiceguard, "_session", FakeSession())
    audio = np.random.default_rng(1).normal(size=12 * 16000)  # 3 חלונות
    expected = voiceguard.fake_probability([3.0, 0.0])  # 30% מ-3 = חלון אחד, החשוד ביותר
    assert voiceguard.score(audio) == pytest.approx(expected)


def test_tropa_score_uses_the_detector(monkeypatch):
    seen = {}

    def fake_detector(audio, batch_size):
        seen["len"] = len(audio)
        return {"ai_score": 0.97, "verdict": "ai"}

    monkeypatch.setattr(tropa, "_detector", fake_detector)
    assert tropa.score(np.zeros(120 * 16000, dtype=np.float32)) == 0.97
    assert seen["len"] == tropa.MAX_SECONDS * 16000  # קוצר כדי לחסוך זמן


# --- הבדיקה check_audio.make_check ---

def _wav(path, seconds):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        n = int(seconds * 16000)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 7))) for i in range(n)))
    return str(path)


def _fake(monkeypatch, score_fn, requires=()):
    fake = SimpleNamespace(NAME="Fake", REPO="me/fake", REVISION="b" * 40, LICENSE="MIT",
                           REQUIRES=requires, score=score_fn)
    monkeypatch.setattr(audio_detectors, "load", lambda name: fake)


def test_voice_check_scores_the_audio(tmp_path, monkeypatch):
    _fake(monkeypatch, lambda audio: 0.9)
    media = Media(video_path="x.mp4", workdir=str(tmp_path), audio_path=_wav(tmp_path / "a.wav", 3))
    result = check_audio.make_check("fake")(media)
    assert result.fake_score == 0.9 and "גבוהה" in result.reasons[0]


def test_voice_check_never_raises(tmp_path, monkeypatch):
    def broken(audio):
        raise RuntimeError("model download failed")

    _fake(monkeypatch, broken)
    media = Media(video_path="x.mp4", workdir=str(tmp_path), audio_path=_wav(tmp_path / "a.wav", 3))
    result = check_audio.make_check("fake")(media)
    assert result.fake_score is None and "download failed" in result.error


def test_voice_check_without_audio_or_packages(tmp_path, monkeypatch):
    _fake(monkeypatch, lambda audio: 0.9)
    assert check_audio.make_check("fake")(Media(video_path="x.mp4", workdir=str(tmp_path))).fake_score is None
    short = Media(video_path="x.mp4", workdir=str(tmp_path), audio_path=_wav(tmp_path / "s.wav", 0.5))
    assert check_audio.make_check("fake")(short).fake_score is None
    _fake(monkeypatch, lambda audio: 0.9, requires=("surely_not_installed_pkg",))
    result = check_audio.make_check("fake")(short)
    assert result.error.startswith("not installed")


def test_regular_audio_check_is_unchanged(tmp_path):
    media = Media(video_path="x.mp4", workdir=str(tmp_path), audio_path=_wav(tmp_path / "a.wav", 1))
    assert check_audio.check(media).fake_score is None  # השופט עדיין לא מקבל ציון קול
