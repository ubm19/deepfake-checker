"""קובץ שהוא לא סרטון (טקסט, PDF, תמונה, סרטון שנקטע) מקבל הודעה ברורה, ולא צהוב "לא בטוח".

בלי אינטרנט ובלי סרטונים. הבדיקה עם ffmpeg האמיתי משתמשת בקובץ טקסט, ומדלגת כשאין ffmpeg.
"""
import logging
import os
import shutil
import tempfile

import pytest

from checker import pipeline, preprocess
from checker.preprocess import NOT_A_VIDEO, NotAVideoError, nothing_to_check
from checker.report import error_markdown
from checker.types import CheckResult, Media


def test_nothing_to_check_only_when_no_frames_and_no_sound():
    assert nothing_to_check(Media(video_path="x", workdir="w"))
    assert not nothing_to_check(Media(video_path="x", workdir="w", keyframes=["frame_0.jpg"]))
    # קובץ קול בלי תמונה עדיין נבדק (תמלול ודפוסי הונאה)
    assert not nothing_to_check(Media(video_path="x", workdir="w", audio_path="audio.wav"))


def test_analyze_stops_before_the_checks_and_still_cleans_up(tmp_path, monkeypatch):
    ran, cleaned = [], []
    monkeypatch.setattr(pipeline, "prepare", lambda path: Media(video_path=path, workdir=str(tmp_path)))
    monkeypatch.setattr(pipeline, "cleanup", lambda media: cleaned.append(media.workdir))
    monkeypatch.setattr(pipeline, "CHECKS", {"image": lambda m: ran.append("image") or CheckResult("image", 0.1)})
    monkeypatch.setattr(pipeline, "decide", lambda results: pytest.fail("השופט לא אמור לרוץ"))
    monkeypatch.delenv("EXPERIMENTAL_CHECKS", raising=False)

    with pytest.raises(NotAVideoError):
        pipeline.analyze("notes.pdf")
    assert ran == []  # אף בדיקה לא רצה על קובץ ריק
    assert cleaned == [str(tmp_path)]  # והקבצים הזמניים נמחקו (פרטיות)


def test_the_message_is_shown_as_is():
    msg = error_markdown(NotAVideoError(NOT_A_VIDEO))
    assert msg == f"⚠️ {NOT_A_VIDEO}"
    assert "סרטון" in msg and "mp4" in msg


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")
def test_a_real_text_file_is_not_a_video(tmp_path, monkeypatch):
    made = []
    real_mkdtemp = tempfile.mkdtemp

    def recording_mkdtemp(**kwargs):  # כדי לבדוק שהתיקייה הזמנית נמחקה בסוף
        made.append(real_mkdtemp(dir=str(tmp_path), **kwargs))
        return made[-1]

    monkeypatch.setattr(preprocess.tempfile, "mkdtemp", recording_mkdtemp)
    notes = tmp_path / "notes.txt"
    notes.write_text("זה לא סרטון", encoding="utf-8")

    with pytest.raises(NotAVideoError):
        pipeline.analyze(str(notes))
    assert made and not os.path.exists(made[0])


def test_app_shows_the_message_without_logging_an_error(monkeypatch, caplog):
    pytest.importorskip("gradio")  # ב-GitHub Actions אין gradio, אז מדלגים
    import app

    def not_a_video(path, frames_dir=None):
        raise NotAVideoError(NOT_A_VIDEO)

    monkeypatch.setattr(app, "analyze", not_a_video)
    with caplog.at_level(logging.ERROR, logger="deepfake-checker"):
        report, frames, _ = app.run("", "document.pdf")
    assert report == f"⚠️ {NOT_A_VIDEO}"
    assert frames == []
    assert caplog.text == ""  # זו לא תקלה שלנו, אז אין מה לכתוב ללוג
