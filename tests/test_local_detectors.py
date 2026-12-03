"""בדיקות לגלאים המקומיים ולבדיקה שמריצה אותם. בלי אינטרנט ובלי להוריד מודלים:
במקום המודל האמיתי יש "מודל מזויף" שמחזיר מספרים קבועים."""
import re
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

from checker import check_local, detectors, pipeline  # noqa: E402
from checker.detectors import detectra, smaug  # noqa: E402
from checker.types import CheckResult, Media  # noqa: E402


# --- הרשימה של הגלאים ---

@pytest.mark.parametrize("name", list(detectors.DETECTORS))
def test_every_detector_has_the_same_interface(name):
    module = detectors.load(name)  # בלי לטעון מודל ובלי חבילות כבדות
    assert module.NAME and module.LICENSE and module.REQUIRES
    assert re.fullmatch(r"[0-9a-f]{40}", module.REVISION)  # גרסה נעולה
    assert callable(module.score)


def test_missing_packages(monkeypatch):
    fake = SimpleNamespace(REQUIRES=("os", "surely_not_installed_pkg"))
    monkeypatch.setattr(detectors, "load", lambda name: fake)
    assert detectors.missing_packages("x") == ["surely_not_installed_pkg"]


# --- Detectra: עיבוד מקדים וכיול, כמו בקוד המקורי ---

def test_detectra_preprocess_shape_and_normalization():
    img = Image.new("RGB", (640, 360), (255, 128, 0))
    x = detectra.preprocess(img)
    assert x.shape == (1, 3, 384, 384) and x.dtype == np.float32
    assert x[0, 0, 0, 0] == pytest.approx((1.0 - 0.485) / 0.229, abs=1e-3)  # ערוץ אדום
    assert x[0, 2, 100, 100] == pytest.approx((0.0 - 0.406) / 0.225, abs=1e-3)  # ערוץ כחול


def test_detectra_probability_matches_its_threshold():
    # לפי Detectra: logit של כ-0.1 הוא בדיוק הסף שלהם, 0.65
    assert detectra.probability(0.0999) == pytest.approx(0.65, abs=1e-3)
    assert detectra.probability(-5) < 0.01 < 0.99 < detectra.probability(5)


def test_detectra_score_uses_the_session(monkeypatch):
    class FakeSession:
        def run(self, outputs, feeds):
            assert outputs == ["logit"] and feeds["pixel_values"].shape == (1, 3, 384, 384)
            return [np.array([[3.0]], dtype=np.float32)]

    monkeypatch.setattr(detectra, "_session", FakeSession())
    scores = detectra.score([Image.new("RGB", (500, 500)), Image.new("RGB", (400, 700))])
    assert scores == [pytest.approx(detectra.probability(3.0))] * 2


def test_smaug_score_returns_floats(monkeypatch):
    calls = {}

    def fake_detector(images, crops, batch_size):
        calls["crops"] = crops
        return [0.25 for _ in images]

    monkeypatch.setattr(smaug, "_detector", fake_detector)
    assert smaug.score([Image.new("RGB", (600, 600))] * 3) == [0.25, 0.25, 0.25]
    assert calls["crops"] in (1, 3)


# --- הבדיקה check_local ---

def _media(tmp_path, n=3):
    frames = []
    for i in range(n):
        path = tmp_path / f"frame_{i}.jpg"
        Image.new("RGB", (64, 48), (i * 40, 0, 0)).save(path)
        frames.append(str(path))
    return Media(video_path="x.mp4", workdir=str(tmp_path), keyframes=frames)


def _fake_detector(monkeypatch, score_fn, requires=()):
    fake = SimpleNamespace(NAME="Fake", REPO="me/fake", REVISION="a" * 40, LICENSE="MIT",
                           REQUIRES=requires, score=score_fn)
    monkeypatch.setattr(detectors, "load", lambda name: fake)
    return fake


def test_local_check_combines_the_two_most_suspicious_frames(tmp_path, monkeypatch):
    _fake_detector(monkeypatch, lambda images: [0.1, 0.9, 0.8][:len(images)])
    result = check_local.make_check("fake")(_media(tmp_path))
    assert result.fake_score == pytest.approx(0.85)
    assert result.details["frame_scores"] == [0.1, 0.9, 0.8]
    assert "גבוהה" in result.reasons[0] and result.error is None


def test_local_check_not_installed(tmp_path, monkeypatch):
    _fake_detector(monkeypatch, lambda images: [0.5], requires=("surely_not_installed_pkg",))
    result = check_local.make_check("fake")(_media(tmp_path))
    assert result.fake_score is None and result.error.startswith("not installed")


def test_local_check_never_raises(tmp_path, monkeypatch):
    def broken(images):
        raise OSError("no internet to download the model")

    _fake_detector(monkeypatch, broken)
    result = check_local.make_check("fake")(_media(tmp_path))
    assert result.fake_score is None and "no internet" in result.error


def test_local_check_without_frames(tmp_path, monkeypatch):
    _fake_detector(monkeypatch, lambda images: [])
    result = check_local.make_check("fake")(Media(video_path="x.mp4", workdir=str(tmp_path)))
    assert result.fake_score is None and result.error == "no keyframes"


# --- הצנרת: הבדיקות הניסיוניות לא מגיעות לשופט ---

def test_experimental_checks_only_when_asked(monkeypatch):
    monkeypatch.delenv("EXPERIMENTAL_CHECKS", raising=False)
    assert list(pipeline.active_checks()) == list(pipeline.CHECKS)
    monkeypatch.setenv("EXPERIMENTAL_CHECKS", "detectra, unknown")
    assert list(pipeline.active_checks()) == list(pipeline.CHECKS) + ["detectra"]


def test_judge_never_sees_experimental_checks(tmp_path, monkeypatch):
    seen = {}

    def fake_decide(results):
        seen.update(results)
        return "verdict"

    # סרטון מדומה. צריך בו לפחות תמונה אחת: בלי תמונה ובלי קול pipeline אומר "זה לא סרטון"
    monkeypatch.setattr(pipeline, "prepare",
                        lambda path: Media(video_path=path, workdir=str(tmp_path), keyframes=["frame_0.jpg"]))
    monkeypatch.setattr(pipeline, "cleanup", lambda media: None)
    monkeypatch.setattr(pipeline, "decide", fake_decide)
    monkeypatch.setattr(pipeline, "CHECKS", {"image": lambda m: CheckResult("image", 0.1)})
    monkeypatch.setattr(pipeline, "EXPERIMENTAL", {"detectra": lambda m: CheckResult("detectra", 0.99)})
    monkeypatch.setattr(pipeline, "AFTER", {})  # כאן בודקים רק את הגלאי הניסיוני, בלי המוח
    monkeypatch.setenv("EXPERIMENTAL_CHECKS", "detectra")

    verdict, results = pipeline.analyze("x.mp4")
    assert verdict == "verdict"
    assert set(results) == {"image", "detectra"}  # המדידה מקבלת את שתיהן
    assert set(seen) == {"image"}  # השופט רק את הקבועה
