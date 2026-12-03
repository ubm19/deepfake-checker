"""בדיקות למדידת המהירות (משימה 6): כמה שניות לקחה כל בדיקה. בלי סרטונים ובלי אינטרנט."""
import time

from checker.types import Media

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
    rows = [{"seconds": 50.0, "timings": "content:30 smaug:10 fingerprint:0.5 brain:1"},
            {"seconds": "30", "timings": "content:10 smaug:12 fingerprint:0.3 brain:1"},
            {"seconds": 5, "timings": ""}]  # סרטון שלא נבדק: מדלגים
    lines = run_tests.compare_timings(rows)
    assert lines[0].startswith("סרטון שלם: חציון 40.0 שניות")
    # הכבדות (תוכן, Smaug) רצות אחת אחרי השנייה: 50-(30+10)-1 = 9 ו-30-(10+12)-1 = 7, החציון 8
    assert lines[1] == "הורדה והכנה (בערך): חציון 8.0 שניות"
    assert "תוכן" in lines[2]  # התוכן הכי איטי (חציון 20), אז הוא ראשון
    assert "טביעת אצבע" in lines[-1]  # והכי מהירה אחרונה


def test_compare_timings_without_data():
    assert run_tests.compare_timings([{"seconds": 3, "timings": ""}]) == []


def _timed(name, log, seconds=0.05):
    """בדיקה מזויפת שרושמת מתי התחילה ומתי נגמרה."""
    def check(media):
        start = time.perf_counter()
        time.sleep(seconds)
        log[name] = (start, time.perf_counter())
        return CheckResult(name, None)
    return check


def _analyze_with(monkeypatch, tmp_path, checks, heavy):
    # סרטון מדומה. צריך בו לפחות תמונה אחת: בלי תמונה ובלי קול pipeline אומר "זה לא סרטון"
    monkeypatch.setattr(pipeline, "prepare",
                        lambda path: Media(video_path=path, workdir=str(tmp_path), keyframes=["frame_0.jpg"]))
    monkeypatch.setattr(pipeline, "cleanup", lambda media: None)
    monkeypatch.setattr(pipeline, "decide", lambda results: sorted(results))
    monkeypatch.setattr(pipeline, "CHECKS", checks)
    monkeypatch.setattr(pipeline, "HEAVY", heavy)
    monkeypatch.setattr(pipeline, "AFTER", {})  # בלי המוח: הבדיקה הזו רק על התור של הכבדות
    monkeypatch.setenv("EXPERIMENTAL_CHECKS", "")
    return pipeline.analyze("x.mp4")


def test_heavy_checks_run_one_at_a_time(monkeypatch, tmp_path):
    log = {}
    checks = {name: _timed(name, log) for name in ("whisper", "model", "light")}
    verdict, results = _analyze_with(monkeypatch, tmp_path, checks, heavy={"whisper", "model"})
    assert verdict == ["light", "model", "whisper"]
    (a_start, a_end), (b_start, b_end) = sorted([log["whisper"], log["model"]])
    assert b_start >= a_end  # הכבדה השנייה התחילה רק אחרי שהראשונה נגמרה
    # הקלה לא חיכתה בתור: היא רצה יחד עם הכבדה הראשונה
    assert log["light"][0] < a_end
    # הזמן שנמדד לכל בדיקה הוא הריצה שלה, בלי ההמתנה בתור
    assert all(results[n].details["run_seconds"] < 0.5 for n in checks)


def test_heavy_list_names_real_checks():
    """שם שגוי ב-HEAVY היה עובר בשקט. כל שם שם חייב להיות בדיקה שקיימת."""
    assert pipeline.HEAVY <= set(pipeline.CHECKS) | set(pipeline.EXPERIMENTAL)
    assert {"content", "smaug", "watermark"} <= pipeline.HEAVY
