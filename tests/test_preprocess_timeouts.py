"""ffmpeg שנתקע לא תוקע את כל הבדיקה: לכל קריאה יש גבול זמן, ואחריו ממשיכים עם מה שיש.

בלי אינטרנט ובלי קבצי סרטון. רוב הבדיקות מחליפות את subprocess.run ב"ffmpeg מזויף", ולכן רצות
גם בלי ffmpeg (כמו ב-GitHub). שתי הבדיקות האחרונות משתמשות ב-ffmpeg האמיתי, ומדלגות כשאין אותו.
"""
import json
import os
import shutil
import subprocess
import time

import pytest

from checker import pipeline, preprocess
from checker.preprocess import NOT_A_VIDEO, NotAVideoError, cleanup, nothing_to_check, prepare

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")


class FakeFfmpeg:
    """עונה במקום ffprobe/ffmpeg. stuck = השלבים שנתקעים (כמו בקובץ שבור), למשל {"frame_2", "audio"}."""

    def __init__(self, monkeypatch, stuck=()):
        self.stuck = set(stuck)
        self.calls = []  # (שלב, הפקודה, הפרמטרים) לכל קריאה
        monkeypatch.setattr(preprocess.subprocess, "run", self)

    def steps(self):
        return [step for step, _, _ in self.calls]

    def __call__(self, cmd, **kwargs):
        if cmd[0] == "ffprobe":
            step = "packets" if "packet=pts_time" in cmd else "probe"
        else:
            step = os.path.basename(cmd[-1]).split(".")[0]  # frame_0 ... frame_5, או audio
        self.calls.append((step, cmd, kwargs))
        if cmd[0] == "ffmpeg":
            with open(cmd[-1], "wb") as f:  # גם ffmpeg שנתקע משאיר לפעמים קובץ חלקי
                f.write(b"x" * 5000)
        if step in self.stuck:
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
        # בקובץ לא כתוב אורך (כמו הקלטה מהדפדפן), אז גם קריאת חותמות הזמן נבדקת כאן
        stdout = {"probe": json.dumps({"format": {}, "streams": [{"codec_type": "video"}]}),
                  "packets": "0.000000,\n2.960000,\n"}.get(step, "")
        return subprocess.CompletedProcess(cmd, 0, stdout, "")


@pytest.fixture
def video(tmp_path, monkeypatch):
    """קובץ "סרטון" בשביל ה-ffmpeg המזויף (מספיק שהוא קיים). הקבצים הזמניים נוצרים בתוך tmp_path."""
    monkeypatch.setattr(preprocess.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(preprocess.tempfile, "tempdir", str(tmp_path))
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"not really a video")
    return str(path)


def test_every_call_has_a_time_limit_and_does_not_read_the_keyboard(video, monkeypatch):
    ffmpeg = FakeFfmpeg(monkeypatch)
    cleanup(prepare(video))
    assert ffmpeg.steps() == ["probe", "packets"] + [f"frame_{i}" for i in range(6)] + ["audio"]
    for step, cmd, kwargs in ffmpeg.calls:
        assert kwargs["timeout"] > 0, step
        assert kwargs["stdin"] is subprocess.DEVNULL, step
        assert cmd[0] == "ffprobe" or cmd[1] == "-nostdin", step
    # הכי גרוע (ffprobe פעמיים, 6 תמונות, קול): עד 5 דקות, ואז הבדיקה ממשיכה
    assert 2 * preprocess.PROBE_SECONDS + 6 * preprocess.FRAME_SECONDS + preprocess.AUDIO_SECONDS <= 300


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired(["ffprobe"], 30), OSError("Too many open files")])
def test_run_never_raises(monkeypatch, error):
    def broken(cmd, **kwargs):
        raise error

    monkeypatch.setattr(preprocess.subprocess, "run", broken)
    result = preprocess._run(["ffprobe", "clip.mp4"])
    assert result.returncode == preprocess.GAVE_UP and result.stdout == ""


@pytest.mark.parametrize("stuck, frames, has_audio", [
    ("probe", 0, True),  # בלי מטא-דאטה אין אורך, אז אין תמונות. אבל הקול עדיין יוצא
    ("packets", 0, True),  # גם כאן: בלי אורך אין תמונות
    ("frame_2", 2, True),  # שתי הראשונות נשמרות. את הבאות כבר לא מנסים, וגם לא את הקובץ החלקי
    ("audio", 6, False),  # כל התמונות, בלי קובץ הקול החלקי
])
def test_a_stuck_step_does_not_stop_the_check(video, monkeypatch, stuck, frames, has_audio):
    ffmpeg = FakeFfmpeg(monkeypatch, stuck={stuck})
    media = prepare(video)  # לא זורק שגיאה
    try:
        assert [os.path.basename(k) for k in media.keyframes] == [f"frame_{i}.jpg" for i in range(frames)]
        assert bool(media.audio_path) == has_audio
        if stuck == "probe":
            assert media.metadata == {} and media.duration is None
        if stuck == "frame_2":
            assert "frame_3" not in ffmpeg.steps()
    finally:
        cleanup(media)


def test_when_everything_is_stuck_the_user_gets_the_plain_message(video, monkeypatch):
    ffmpeg = FakeFfmpeg(monkeypatch, stuck={"probe", "packets", "audio"} | {f"frame_{i}" for i in range(6)})
    cleaned = []
    monkeypatch.setattr(pipeline, "cleanup", lambda media: (cleaned.append(media.workdir), cleanup(media)))
    with pytest.raises(NotAVideoError) as caught:
        pipeline.analyze(video)
    assert str(caught.value) == NOT_A_VIDEO  # "לא הצלחנו לקרוא את הקובץ הזה כסרטון..."
    assert ffmpeg.steps() == ["probe", "audio"]
    assert cleaned and not os.path.exists(cleaned[0])  # והקבצים הזמניים נמחקו (פרטיות)


def _spy(monkeypatch, timeout=None):
    """מריץ את ffmpeg האמיתי, ורושם את הפרמטרים. timeout: לקצר את הגבול (כדי שהבדיקה תהיה מהירה)."""
    calls, real_run = [], subprocess.run

    def run(cmd, **kwargs):
        calls.append(kwargs)
        return real_run(cmd, **{**kwargs, "timeout": timeout or kwargs["timeout"]})

    monkeypatch.setattr(preprocess.subprocess, "run", run)
    return calls


@needs_ffmpeg
def test_a_normal_video_still_gets_six_keyframes_and_sound(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", "3", "-c:v", "mpeg4", str(video)], check=True)
    calls = _spy(monkeypatch)
    media = prepare(str(video))
    try:
        assert len(media.keyframes) == preprocess.DEFAULT_FRAMES
        assert media.audio_path and os.path.getsize(media.audio_path) > 1000
        assert media.duration == pytest.approx(3.0, abs=0.1)
        assert all(kw["timeout"] and kw["stdin"] is subprocess.DEVNULL for kw in calls)
    finally:
        cleanup(media)


@needs_ffmpeg
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="אין צינורות (FIFO) במערכת הזו")
def test_a_file_that_never_arrives_is_given_up_on(tmp_path, monkeypatch):
    # צינור (FIFO) שאף אחד לא כותב אליו: ffprobe ו-ffmpeg מחכים לו לנצח. לפני התיקון הבדיקה נתקעה כאן
    fifo = str(tmp_path / "stuck.mp4")
    os.mkfifo(fifo)
    _spy(monkeypatch, timeout=1)
    start = time.monotonic()
    media = prepare(fifo)
    cleanup(media)
    assert time.monotonic() - start < 20
    assert nothing_to_check(media)  # ומכאן analyze נותן את ההודעה "לא הצלחנו לקרוא את הקובץ הזה כסרטון"
    with pytest.raises(OSError):  # אף אחד כבר לא מחכה בצד השני של הצינור: ffprobe ו-ffmpeg נהרגו
        os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
