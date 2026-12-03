"""סרטון שבקובץ שלו לא כתוב אורך (למשל הקלטה מהדפדפן) עדיין מקבל תמונות מפתח.

בלי אינטרנט ובלי קבצי סרטון בגיט. הבדיקות עם ffmpeg יוצרות סרטון קטן של 3 שניות בתיקייה זמנית
(תמונת בדיקה צבעונית של ffmpeg עצמו), ומדלגות כשאין ffmpeg (כמו ב-GitHub).
"""
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from checker import preprocess
from checker.preprocess import cleanup, duration_from_packets, prepare

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")


def _fake_ffprobe(monkeypatch, stdout):
    monkeypatch.setattr(preprocess, "_run", lambda cmd: SimpleNamespace(stdout=stdout))


def test_duration_is_the_last_timestamp(monkeypatch):
    # ככה ffprobe מדפיס: שורה לכל מנה, לפעמים עם פסיק בסוף, ולפעמים N/A
    _fake_ffprobe(monkeypatch, "0.000000,\n0.040000,\nN/A\n\n2.922000,\n2.962000,\n")
    assert duration_from_packets("rec.webm") == pytest.approx(2.962)


def test_no_timestamps_means_no_duration(monkeypatch):
    _fake_ffprobe(monkeypatch, "")
    assert duration_from_packets("notes.txt") is None
    _fake_ffprobe(monkeypatch, "0.000000\n")  # תמונה בודדת: חותמת אחת, באפס
    assert duration_from_packets("image.png") is None


def _make_video(path, live):
    """סרטון בדיקה של 3 שניות. live=True: כמו הקלטה מהדפדפן, בלי אורך כתוב בקובץ."""
    extra = ["-live", "1", "-f", "matroska"] if live else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25",
                    "-t", "3", "-c:v", "mpeg4", *extra, str(path)], check=True)


@needs_ffmpeg
def test_video_without_a_written_duration_still_gets_keyframes(tmp_path):
    video = tmp_path / "recording.mkv"
    _make_video(video, live=True)
    media = prepare(str(video))
    try:
        assert media.duration == pytest.approx(3.0, abs=0.2)
        assert len(media.keyframes) == preprocess.DEFAULT_FRAMES
    finally:
        cleanup(media)


@needs_ffmpeg
def test_a_normal_video_does_not_need_the_extra_step(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    _make_video(video, live=False)
    monkeypatch.setattr(preprocess, "duration_from_packets", lambda path: pytest.fail("לא צריך: האורך כתוב בקובץ"))
    media = prepare(str(video))
    try:
        assert media.duration == pytest.approx(3.0, abs=0.1)
        assert len(media.keyframes) == preprocess.DEFAULT_FRAMES
    finally:
        cleanup(media)
