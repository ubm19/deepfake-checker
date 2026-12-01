"""בדיקות למדידת המהירות (משימה 6): כמה שניות לקחה כל בדיקה. בלי סרטונים ובלי אינטרנט."""
import time

import run_tests
from checker import pipeline
from checker.types import CheckResult


def test_safe_measures_seconds():
    def slow_check(media):
        time.sleep(0.05)
        return CheckResult("slow", 0.2)

    result = pipeline._safe("slow", slow_check, media=None)
    assert result.fake_score == 0.2
    assert 0.04 <= result.details["run_seconds"] < 5


def test_safe_measures_seconds_also_when_the_check_fails():
    def broken_check(media):
        raise RuntimeError("boom")

    result = pipeline._safe("broken", broken_check, media=None)
    assert result.fake_score is None and "boom" in result.error  # החוזה: לא זורק, מחזיר None
    assert "run_seconds" in result.details


def test_safe_keeps_the_details_the_check_wrote():
    result = pipeline._safe("x", lambda m: CheckResult("x", 0.5, details={"seconds": 3.0}), media=None)
    assert result.details["seconds"] == 3.0  # הזמן שהגלאי המקומי מדד בעצמו לא נדרס
    assert "run_seconds" in result.details


def test_safe_survives_details_none():
    result = pipeline._safe("x", lambda m: CheckResult("x", 0.5, details=None), media=None)
    assert result.fake_score == 0.5 and "run_seconds" in result.details


def test_timings_column():
    results = {"content": CheckResult("content", 0.1, details={"run_seconds": 12.3}),
               "image": CheckResult("image", None, details={}),  # בלי מדידה: לא מופיע
               "brain": CheckResult("brain", 0.4, details={"run_seconds": 0.01})}
    assert run_tests.score_columns(results)["timings"] == "content:12.3 brain:0.01"


def test_compare_timings_slowest_first():
    rows = [{"seconds": 40.0, "timings": "content:30 smaug:10 fingerprint:0.5 brain:1"},
            {"seconds": "20", "timings": "content:10 smaug:12 fingerprint:0.3 brain:1"},
            {"seconds": 5, "timings": ""}]  # סרטון שלא נבדק: מדלגים
    lines = run_tests.compare_timings(rows)
    assert lines[0].startswith("סרטון שלם: חציון 30.0 שניות")
    # הורדה והכנה: 40-30-1 = 9 ו-20-12-1 = 7, החציון 8
    assert lines[1] == "הורדה והכנה (בערך): חציון 8.0 שניות"
    assert "תוכן" in lines[2]  # התוכן הכי איטי (חציון 20), אז הוא ראשון
    assert "טביעת אצבע" in lines[-1]  # והכי מהירה אחרונה


def test_compare_timings_without_data():
    assert run_tests.compare_timings([{"seconds": 3, "timings": ""}]) == []
