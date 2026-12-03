"""בדיקות להודעות שהמשתמש רואה כשהבדיקה נכשלה. בלי אינטרנט ובלי סרטונים."""
import logging
import re

import pytest

from checker.fetch import FetchError
from checker.report import MISSING_FILE, UNEXPECTED, error_markdown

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
