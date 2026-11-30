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


def test_shard_splits_rows_without_losing_any():
    rows = list(range(10))
    parts = [run_tests.shard(rows, f"{k}/3") for k in (1, 2, 3)]
    assert sorted(sum(parts, [])) == rows
    assert run_tests.shard(rows, "") == rows


def test_local_detector_columns():
    res = _results()
    res["detectra"] = CheckResult("detectra", 0.91, 0.5, ["גבוה"],
                                  details={"frame_scores": [0.9, 0.92], "seconds": 1.5})
    cols = run_tests.score_columns(res)
    assert cols["score_detectra"] == 91 and cols["detectra_frames"] == "90 92"
    assert cols["detectra_seconds"] == 1.5
    assert cols["score_smaug"] == "" and cols["smaug_frames"] == ""
    assert "Detectra 91% (90 92)" in run_tests.scores_line(cols)


def test_compare_detectors():
    rows = [
        {"expected": "מזויף", "score_detectra": 95},
        {"expected": "מזויף", "score_detectra": 40},
        {"expected": "אמיתי", "score_detectra": 10},
        {"expected": "אמיתי, הקשר שקרי", "score_detectra": 70},
        {"expected": "אמיתי", "score_detectra": ""},  # לא נבדק: לא נספר
    ]
    lines = run_tests.compare_detectors(rows, thresholds=(50, 90))
    assert lines[0] == "Detectra: 2 זיופים, 2 אמיתיים, AUC 0.75"
    assert "מעל 50%: תפס 1 מתוך 2 זיופים | סימן בטעות 1 מתוך 2 אמיתיים" in lines[1]
    assert "מעל 90%: תפס 1 מתוך 2 זיופים | סימן בטעות 0 מתוך 2 אמיתיים" in lines[2]
    assert not any(line.startswith("Smaug") for line in lines)  # גלאי בלי ציונים לא מוצג


def test_summary_reads_numbers_back_from_csv(tmp_path, capsys):
    path = tmp_path / "results.csv"
    path.write_text("url,expected,result,score_detectra\n"
                    "a,מזויף,צהוב,95\nb,אמיתי,צהוב,10\nc,אמיתי,,\n", encoding="utf-8")
    rows = run_tests.load_results([str(path)])
    assert rows[0]["score_detectra"] == 95.0 and rows[2]["score_detectra"] == ""
    run_tests.summary([str(path)])
    out = capsys.readouterr().out
    assert "2 סרטונים נבדקו, 1 לא נבדקו" in out and "AUC 1.00" in out
