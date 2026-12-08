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
    monkeypatch.setattr(preprocess, "_run", lambda cmd, timeout: SimpleNamespace(stdout=stdout))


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


# --- גבולות זמן: ffmpeg שנתקע לא תוקע את הבדיקה ---
# בלי ffmpeg אמיתי (כמו ב-GitHub): subprocess.run מזויף. קריאה "תקועה" זורקת TimeoutExpired,
# בדיוק מה ש-subprocess.run עושה באמת כשנגמר הזמן.

FAKE_PROBE = '{"format": {"duration": "10.0"}, "streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}'


def _fake_tools(monkeypatch, tmp_path, stuck=lambda cmd: False):
    """ffprobe ו-ffmpeg מזויפים, לסרטון של 10 שניות עם תמונה וקול. מחזיר (קובץ, רשימת הקריאות)."""
    calls = []
    monkeypatch.setattr(preprocess.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(preprocess.tempfile, "mkdtemp", lambda prefix: str(tmp_path))  # נמחק בסוף הבדיקה

    def fake_run(cmd, **kwargs):
        calls.append(kwargs)
        if cmd[0] == "ffmpeg":  # כותב לקובץ שבסוף הפקודה. גם כשהוא נתקע אחר כך, נשאר קובץ חלקי
            with open(cmd[-1], "wb") as f:
                f.write(b"x" * 2000)
        if stuck(cmd):
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 0, stdout=FAKE_PROBE if cmd[0] == "ffprobe" else "", stderr="")

    monkeypatch.setattr(preprocess.subprocess, "run", fake_run)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")
    return str(clip), calls


def test_every_call_has_a_time_limit_and_no_keyboard(tmp_path, monkeypatch):
    clip, calls = _fake_tools(monkeypatch, tmp_path)
    media = prepare(clip)
    assert len(media.keyframes) == preprocess.DEFAULT_FRAMES and media.audio_path
    # ffprobe פעם אחת, 6 תמונות מפתח, ואז הקול
    assert [kw["timeout"] for kw in calls] == ([preprocess.PROBE_TIMEOUT] + [preprocess.FRAME_TIMEOUT] * 6
                                               + [preprocess.AUDIO_TIMEOUT])
    assert all(kw["stdin"] is subprocess.DEVNULL for kw in calls)  # ffmpeg לא קורא מהמקלדת


def test_stuck_ffprobe_means_no_metadata_and_no_frames(tmp_path, monkeypatch):
    clip, _ = _fake_tools(monkeypatch, tmp_path, stuck=lambda cmd: cmd[0] == "ffprobe")
    media = prepare(clip)  # לא זורק שגיאה
    assert media.metadata == {} and media.duration is None
    assert media.keyframes == []


def test_stuck_audio_keeps_the_frames(tmp_path, monkeypatch):
    clip, _ = _fake_tools(monkeypatch, tmp_path, stuck=lambda cmd: "-vn" in cmd)
    media = prepare(clip)
    assert len(media.keyframes) == preprocess.DEFAULT_FRAMES
    assert media.audio_path is None  # גם הקובץ החלקי שנשאר לא נחשב קול


def test_a_stuck_frame_is_skipped_and_the_others_kept(tmp_path, monkeypatch):
    clip, _ = _fake_tools(monkeypatch, tmp_path, stuck=lambda cmd: cmd[-1].endswith("frame_2.jpg"))
    media = prepare(clip)
    assert len(media.keyframes) == preprocess.DEFAULT_FRAMES - 1
    assert not any(path.endswith("frame_2.jpg") for path in media.keyframes)
    assert media.audio_path


def test_when_everything_is_stuck_it_ends_as_not_a_video(tmp_path, monkeypatch):
    clip, _ = _fake_tools(monkeypatch, tmp_path, stuck=lambda cmd: True)
    media = prepare(clip)
    assert preprocess.nothing_to_check(media)  # ואז analyze מציג את ההודעה בעברית (NOT_A_VIDEO)


def test_duration_from_packets_gives_up_on_a_stuck_ffprobe(tmp_path, monkeypatch):
    clip, _ = _fake_tools(monkeypatch, tmp_path, stuck=lambda cmd: True)
    assert duration_from_packets(clip) is None
