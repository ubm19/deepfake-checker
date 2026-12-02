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


def _rows(values_by_round):
    """שורות מומצאות: לכל סבב, רשימה של (מזויף?, ערך)."""
    rows = []
    for rnd, items in values_by_round.items():
        for fake, value in items:
            rows.append({"expected": "מזויף" if fake else "אמיתי", "round": rnd, "voice_digital_silence": value})
    return rows


def test_per_round_auc_and_the_stability_mark():
    good = [(True, 0.9)] * 5 + [(False, 0.1)] * 5  # מבדיל מצוין בכל סבב
    lines = run_tests.compare_features(_rows({"1": good, "2": good, "3": good}))
    assert "   לפי סבב: סבב 1: 1.00 | סבב 2: 1.00 | סבב 3: 1.00  ✓ מחזיק בכל הסבבים" in lines
    assert lines[-1] == "מחזיקים בכל הסבבים: שקט דיגיטלי"


def test_a_number_that_flips_between_rounds_does_not_hold():
    good = [(True, 0.9)] * 5 + [(False, 0.1)] * 5
    flipped = [(True, 0.1)] * 5 + [(False, 0.9)] * 5
    lines = run_tests.compare_features(_rows({"1": good, "2": flipped}))
    assert "   לפי סבב: סבב 1: 1.00 | סבב 2: 0.00" in lines
    assert lines[-1] == "מחזיקים בכל הסבבים: אף אחד"


def test_small_round_is_not_counted_and_blocks_the_mark():
    good = [(True, 0.9)] * 5 + [(False, 0.1)] * 5
    tiny = [(True, 0.9)] * 2 + [(False, 0.1)] * 2  # פחות מ-5 מכל סוג
    per_round = run_tests.per_round_auc(_rows({"1": good, "2": tiny}), "voice_digital_silence")
    assert per_round == [("1", 1.0), ("2", None)]
    assert not run_tests.holds_in_every_round(per_round)


def test_no_round_column_no_per_round_lines():
    rows = [{k: v for k, v in r.items() if k != "round"}
            for r in _rows({"1": [(True, 0.9)] * 5 + [(False, 0.1)] * 5})]
    lines = run_tests.compare_features(rows)
    assert len(lines) == 1 and lines[0].startswith("שקט דיגיטלי: AUC 1.00")


def test_labels_have_a_round_for_every_video():
    import csv

    with open(run_tests.LABELS, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all((r.get("round") or "").strip().isdigit() for r in rows)
    rounds = [int(r["round"]) for r in rows]
    assert rounds == sorted(rounds)  # סבב חדש תמיד בסוף הקובץ
