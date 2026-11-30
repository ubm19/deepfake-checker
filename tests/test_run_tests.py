"""בדיקות לטבלת התוצאות של run_tests.py: הציונים של כל בדיקה. בלי סרטונים ובלי אינטרנט."""
import run_tests
from checker.types import CheckResult


def _results():
    return {
        "signature": CheckResult("signature", None, 0.1, ["אין חתימה"]),
        "source": CheckResult("source", None, 0.0, ["חפשו את התמונות"]),
        "image": CheckResult("image", 0.123, 0.7, ["גלאי ה-AI לא מצא סימנים"],
                             details={"frame_scores": [0.05, 0.3, 0.08]}),
        "audio": CheckResult("audio", None, 0.0, ["לא פעיל"], error="not implemented"),
        "content": CheckResult("content", 0.4, 0.5, ["יש דפוסים"],
                               details={"patterns": {"בקשת פרטים": ["פרטי החשבון"]}}),
    }


def test_score_columns_gives_percent_or_empty():
    cols = run_tests.score_columns(_results())
    assert cols["score_image"] == 12
    assert cols["score_content"] == 40
    assert cols["score_signature"] == "" and cols["score_audio"] == ""  # אין מידע = ריק, לא 0
    assert cols["image_frames"] == "5 30 8"
    assert cols["patterns"] == "בקשת פרטים: פרטי החשבון"


def test_columns_do_not_overwrite_labels_columns():
    """labels.csv כבר מכיל עמודה בשם source (קישור לבדיקת העובדות). אסור לדרוס אותה."""
    row = {"url": "u", "file": "", "expected": "מזויף", "danger_type": "", "source": "https://fact.check",
           "note": ""}
    assert not set(row) & set(run_tests.score_columns(_results()))


def test_skipped_video_has_the_same_columns():
    """חשוב לכתיבת results.csv: לכל השורות יש אותן עמודות, גם לסרטון שלא נבדק."""
    empty = run_tests.score_columns(None)
    assert empty.keys() == run_tests.score_columns(_results()).keys()
    assert all(value == "" for value in empty.values())


def test_scores_line_shows_every_check():
    line = run_tests.scores_line(run_tests.score_columns(_results()))
    assert "תמונה 12% (5 30 8)" in line
    assert "קול -" in line and "חתימה -" in line
    assert "תוכן 40%" in line
    assert "פרטי החשבון" in line


def test_check_row_without_link_or_file():
    color, message, results = run_tests.check_row({"url": "", "file": ""})
    assert color is None and results is None and message


def test_failed_check_says_why():
    res = _results()
    res["image"] = CheckResult("image", None, 0.0, ["גלאי ה-AI לא החזיר תשובה."],
                               error="Daily usage limit reached")
    cols = run_tests.score_columns(res)
    assert cols["errors"] == "תמונה: Daily usage limit reached"  # הקול "לא פעיל עדיין" לא מוצג
    assert "✗ בדיקה שנכשלה: תמונה: Daily usage limit reached" in run_tests.scores_line(cols)


def test_keys_warning(monkeypatch):
    monkeypatch.delenv("SIGHTENGINE_API_USER", raising=False)
    assert "תא 2" in run_tests.keys_warning()
    monkeypatch.setenv("SIGHTENGINE_API_USER", "user")
    monkeypatch.setenv("SIGHTENGINE_API_SECRET", "secret")
    assert run_tests.keys_warning() is None
