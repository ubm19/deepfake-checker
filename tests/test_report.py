"""בדיקות להודעות שהמשתמש רואה כשהבדיקה נכשלה. בלי אינטרנט ובלי סרטונים."""
import logging
import re

import pytest

from checker.fetch import FetchError
from checker.report import (BOTH_INPUTS, MISSING_FILE, NO_INPUT, UNEXPECTED, error_markdown,
                            input_problem)

HEBREW = re.compile("[֐-׿]")


def test_fetch_error_is_shown_as_is():
    # ההודעות של FetchError כבר כתובות בעברית בשביל המשתמש
    msg = error_markdown(FetchError("הסרטון כבר לא זמין בקישור הזה (אולי נמחק)."))
    assert msg == "⚠️ הסרטון כבר לא זמין בקישור הזה (אולי נמחק)."


def test_unexpected_error_hides_the_technical_text():
    msg = error_markdown(ValueError("could not broadcast input array from shape (3,) into shape (2,)"))
    assert msg == UNEXPECTED
    assert "broadcast" not in msg and "ValueError" not in msg
    assert HEBREW.search(msg)
    assert "לא סימן שהסרטון מזויף" in msg  # תקלה שלנו היא לא ראיה נגד הסרטון


def test_missing_file_does_not_show_the_server_path():
    msg = error_markdown(FileNotFoundError(2, "No such file or directory", "/tmp/gradio/abc/video.mp4"))
    assert msg == MISSING_FILE
    assert "/tmp" not in msg


def test_app_shows_hebrew_and_logs_the_details(monkeypatch, caplog):
    pytest.importorskip("gradio")  # ב-GitHub Actions אין gradio, אז מדלגים
    import app

    def broken(url, frames_dir=None):
        raise KeyError("fake_score")

    monkeypatch.setattr(app, "analyze_url", broken)
    with caplog.at_level(logging.ERROR, logger="deepfake-checker"):
        report, frames, _ = app.run("https://www.tiktok.com/@a/video/1", None)
    assert report == UNEXPECTED
    assert "fake_score" not in report
    assert frames == []
    assert "fake_score" in caplog.text  # הפרטים הטכניים הגיעו ללוג, בשביל מי שמתקן


# --- קישור או קובץ (משימה 36) ---
LINK = "https://www.tiktok.com/@a/video/1"
FILE = "/tmp/gradio/abc/whatsapp.mp4"


def test_one_input_is_fine():
    assert input_problem(LINK, None) is None
    assert input_problem("", FILE) is None
    assert input_problem("   ", FILE) is None  # תיבה עם רווחים בלבד = אין קישור, בודקים את הקובץ


def test_nothing_to_check_asks_for_a_link():
    assert input_problem("", None) == NO_INPUT
    assert input_problem(None, None) == NO_INPUT
    assert input_problem("  ", None) == NO_INPUT


def test_link_and_file_together_asks_which_one():
    msg = input_problem(LINK, FILE)
    assert msg == BOTH_INPUTS
    assert HEBREW.search(msg)
    assert "קישור" in msg and "קובץ" in msg


def _no_check(*args, **kwargs):
    raise AssertionError("לא אמורים לבדוק כלום כשלא ברור מה לבדוק")


def test_app_does_not_check_the_old_link_instead_of_the_file(monkeypatch):
    # הבאג: אחרי בדיקה של קישור, העלאת קובץ ו"בדוק" בדקו שוב את הקישור הישן
    pytest.importorskip("gradio")  # ב-GitHub Actions אין gradio, אז מדלגים
    import app

    monkeypatch.setattr(app, "analyze_url", _no_check)
    monkeypatch.setattr(app, "analyze", _no_check)
    report, frames, _ = app.run(LINK, FILE)
    assert report == BOTH_INPUTS
    assert frames == []


def test_app_checks_the_file_when_the_link_box_is_blank(monkeypatch):
    pytest.importorskip("gradio")
    import app

    checked = []

    def fake_analyze(path, frames_dir=None):
        checked.append(path)
        raise FileNotFoundError(path)  # מספיק לדעת מה נבדק; ההודעה תהיה MISSING_FILE

    monkeypatch.setattr(app, "analyze_url", _no_check)
    monkeypatch.setattr(app, "analyze", fake_analyze)
    report, _, _ = app.run("  ", FILE)
    assert checked == [FILE]
    assert report == MISSING_FILE


def test_app_clears_the_other_input():
    # העלאת קובץ מוחקת את הקישור, והקלדת קישור מורידה את הקובץ (ראו app.py)
    pytest.importorskip("gradio")
    import app

    events = [(list(target), list(dep["outputs"]))
              for dep in app.demo.config["dependencies"] for target in dep.get("targets", [])]
    assert ([app.video._id, "upload"], [app.url._id]) in events
    assert ([app.url._id, "input"], [app.video._id]) in events
