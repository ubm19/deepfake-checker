"""בדיקות לחיפוש סימן המים (check_watermark). הכללים נבדקים בלי OCR אמיתי: נותנים להם "מה ה-OCR קרא"."""
import pytest

from checker import check_watermark
from checker.check_watermark import find_marks
from checker.types import Media

W, H = 720, 1280  # תמונה לאורך, כמו בטיקטוק


def item(kind, text, box=(10, 10, 100, 60), score=0.99):
    return (kind, text, score, box, W, H)


def frames(*items_per_frame):
    return [list(items) for items in items_per_frame]


# --- Sora: רק כשהמילה לבד, בגודל ובמקום של סימן מים, ובשתי תמונות לפחות ---

SORA_RIGHT_EDGE = (600, 640, 700, 700)  # גובה 60/1280 = 4.7%, ליד הצד הימני


def test_sora_mark_in_two_frames():
    found = find_marks(frames([item("full", "Sora", SORA_RIGHT_EDGE)], [item("corners", "Sora")]))
    assert found == {"Sora": 2}


def test_sora_in_one_frame_is_not_enough():
    assert find_marks(frames([item("full", "Sora", SORA_RIGHT_EDGE)], [])) == {}


@pytest.mark.parametrize("text, box", [
    ("I love Sora videos", SORA_RIGHT_EDGE),  # חלק ממשפט
    ("sora", SORA_RIGHT_EDGE),  # לא באותה צורה כמו הסימן
    ("Sora", (300, 600, 420, 680)),  # באמצע התמונה
    ("Sora", (600, 300, 700, 700)),  # גדול מדי: כותרת, לא סימן מים
])
def test_sora_like_text_that_is_not_a_watermark(text, box):
    assert find_marks(frames([item("full", text, box)], [item("full", text, box)])) == {}


# --- Veo: רק בפינה הימנית התחתונה, בשלוש תמונות לפחות. "veo" בספרדית לא נחשב ---

def test_veo_in_corner_three_frames():
    corner = [item("bottom_right", "Veo")]
    assert find_marks(frames(corner, corner, corner)) == {"Veo": 3}
    assert find_marks(frames(corner, corner)) == {}


def test_spanish_veo_is_not_a_watermark():
    sub = [item("full", "No lo veo claro"), item("full", "Veo", SORA_RIGHT_EDGE)]
    assert find_marks(frames(sub, sub, sub)) == {}


# --- שמות חזקים ---

@pytest.mark.parametrize("text, name", [
    ("KlingAI 3.0", "Kling AI"),
    ("Kling Al 3.0", "Kling AI"),  # ה-OCR קורא AI כ-Al
    ("MINIMAXHailuo AI", "Hailuo AI"),
    ("Vidu Al", "Vidu AI"),
    ("AI生成", "תווית AI סינית"),
    ("可灵AI 3.0", "可灵AI (Kling)"),
])
def test_strong_marks(text, name):
    assert find_marks(frames([item("corners", text)], [item("corners", text)])) == {name: 2}


def test_long_headline_is_not_a_watermark():
    text = "Kling AI launches a new model for video creators"
    assert find_marks(frames([item("full", text)], [item("full", text)])) == {}


def test_unsure_ocr_is_ignored():
    weak = [item("corners", "KlingAI 3.0", score=0.5)]
    assert find_marks(frames(weak, weak)) == {}


# --- הבדיקה עצמה ---

def test_not_installed(monkeypatch, tmp_path):
    monkeypatch.setattr(check_watermark, "REQUIRES", ("surely_not_installed_pkg",))
    result = check_watermark.check(Media(video_path="x.mp4", workdir=str(tmp_path), keyframes=["a.jpg"]))
    assert result.fake_score is None and result.error.startswith("not installed")


def test_check_with_fake_ocr(monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    class FakeOutput:
        def __init__(self, txts):
            self.txts = txts
            self.scores = [0.99] * len(txts)
            self.boxes = [[[0, 0], [50, 0], [50, 20], [0, 20]]] * len(txts)

    monkeypatch.setattr(check_watermark, "REQUIRES", ("cv2",))  # ה-OCR מזויף, לא צריך את rapidocr
    monkeypatch.setattr(check_watermark, "_get_engine", lambda: lambda image: FakeOutput(["Hailuo AI"]))
    paths = []
    for i in range(3):
        path = tmp_path / f"f{i}.jpg"
        cv2.imwrite(str(path), np.zeros((400, 300, 3), dtype=np.uint8))
        paths.append(str(path))
    result = check_watermark.check(Media(video_path="x.mp4", workdir=str(tmp_path), keyframes=paths))
    assert result.fake_score == 0.95 and "Hailuo AI" in result.reasons[0]


def test_nothing_found_is_no_information(monkeypatch, tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    class Empty:
        txts = None

    monkeypatch.setattr(check_watermark, "REQUIRES", ("cv2",))
    monkeypatch.setattr(check_watermark, "_get_engine", lambda: lambda image: Empty())
    path = tmp_path / "f.jpg"
    cv2.imwrite(str(path), np.zeros((400, 300, 3), dtype=np.uint8))
    result = check_watermark.check(Media(video_path="x.mp4", workdir=str(tmp_path), keyframes=[str(path)]))
    assert result.fake_score is None and result.error is None  # "אין מידע", לא "נראה אמיתי"
