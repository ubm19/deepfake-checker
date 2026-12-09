"""בדיקות לקול מול תמונה (checker/check_avsync.py). "סרטון" = מסך שחור שמהבהב לבן, "קול" = צפצוף.

בלי סרטונים ובלי אינטרנט. רק הבדיקה האחרונה צריכה ffmpeg (היא יוצרת סרטון קטן), ומדלגת בלעדיו.
"""
import shutil
import subprocess
import wave

import numpy as np
import pytest

import run_tests
from checker import check_avsync as ca
from checker import pipeline
from checker.preprocess import cleanup, prepare
from checker.types import CheckResult, Media

RATE = ca.voice.RATE
EVENTS = (1.0, 2.3, 3.1, 4.6, 5.4, 6.9, 8.2)  # מתי יש הבהוב (וצפצוף), 0.2 שניות כל אחד. מרווחים לא קבועים


def flashes(times=EVENTS, seconds=10.0):
    """פריימים (10 בשנייה) של מסך שחור, שהופך ללבן ל-0.2 שניות מכל זמן ב-times."""
    t = np.round(np.arange(int(seconds * ca.FPS)) / ca.FPS, 3)
    on = np.any([(t >= s) & (t < s + 0.2) for s in times], axis=0)
    frames = np.zeros((len(t), 8, 8), np.float32)
    frames[on] = 255.0
    return frames


def beeps(times=EVENTS, seconds=10.0, delay=0.0):
    """קול: צפצוף של 0.2 שניות מכל זמן ב-times (אחרי delay שניות), ושקט מוחלט בין לבין."""
    t = np.arange(int(seconds * RATE)) / RATE
    on = np.any([(t >= s + delay) & (t < s + delay + 0.2) for s in times], axis=0)
    return (0.5 * np.sin(2 * np.pi * 880 * t) * on).astype(np.float32)


def write_wav(path, audio):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return str(path)


def test_sound_after_the_picture_gives_a_positive_lag():
    base = np.random.default_rng(0).random(203)
    picture, sound = base[3:], base[:-3]  # הקול חוזר על התמונה 3 מדידות (0.3 שניות) אחריה
    numbers = ca.sync_numbers(picture, sound)
    assert numbers["lag"] == pytest.approx(0.3) and numbers["peak"] == pytest.approx(1.0)
    assert abs(numbers["corr0"]) < 0.3 and numbers["sharpness"] > 0.8
    assert ca.sync_numbers(sound, picture)["lag"] == pytest.approx(-0.3)  # הפוך: הקול מקדים


def test_unrelated_series_have_a_low_peak():
    rng = np.random.default_rng(1)
    numbers = ca.sync_numbers(rng.random(300), rng.random(300))
    assert numbers["peak"] < 0.3 and numbers["sharpness"] < 0.3


def test_flat_short_or_broken_series_give_none():
    empty = {"corr0": None, "peak": None, "lag": None, "sharpness": None}
    wiggly = np.random.default_rng(2).random(100)
    assert ca.sync_numbers(np.ones(100), wiggly) == empty  # תמונה שלא זזה
    assert ca.sync_numbers(wiggly, np.zeros(100)) == empty  # קול שלא משתנה
    assert ca.sync_numbers(wiggly[:20], wiggly[:20]) == empty  # 2 שניות: קצר מדי
    assert ca.sync_numbers([], []) == empty
    assert ca.sync_numbers(np.full(100, np.nan), wiggly) == empty


def test_envelopes_flash_and_beep_line_up():
    """אותו שעון: הבהוב וצפצוף באותו רגע יוצאים בלי השהיה, וצפצוף שמאחר ב-0.4 שניות יוצא 0.4."""
    picture = ca.motion_envelope(flashes())
    assert np.flatnonzero(picture > 1).tolist()[:2] == [9, 11]  # השינוי אל הלבן ובחזרה אל השחור
    together = ca.sync_numbers(picture, ca.sound_envelope(beeps()))
    assert together["lag"] == 0.0 and together["peak"] > 0.5
    late = ca.sync_numbers(picture, ca.sound_envelope(beeps(delay=0.4)))
    assert late["lag"] == pytest.approx(0.4) and late["peak"] > 0.5


def test_sound_envelope_survives_silence():
    assert np.isfinite(ca.sound_envelope(np.zeros(RATE * 5, np.float32))).all()  # בלי לוג של 0
    assert len(ca.sound_envelope(np.zeros(100, np.float32))) == 0


def test_start_gap_realigns_late_sound():
    meta = {"streams": [{"codec_type": "video", "start_time": "0.000000"},
                        {"codec_type": "audio", "start_time": "0.300000"}]}
    assert ca.start_gap(meta) == pytest.approx(0.3)
    assert ca.start_gap({}) == 0.0 and ca.start_gap({"streams": [{"codec_type": "audio"}]}) == 0.0
    motion, sound = ca.align(np.arange(10.0), np.arange(10.0), 0.3)
    assert motion[0] == 3.0 and sound[0] == 0.0  # הקול הראשון שייך לתמונה הרביעית
    motion, sound = ca.align(np.arange(10.0), np.arange(10.0), -0.2)
    assert motion[0] == 0.0 and sound[0] == 2.0


def test_check_measures_without_a_score(tmp_path, monkeypatch):
    monkeypatch.setattr(ca.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(ca, "read_frames", lambda path: flashes())
    media = Media(video_path="x.mp4", workdir="/tmp", audio_path=write_wav(tmp_path / "a.wav", beeps()))
    res = ca.check(media)
    assert res.fake_score is None and res.error is None  # רק מודדים (חוק 3)
    assert res.details["lag"] == 0.0 and res.details["samples"] == 99


def test_check_errors_never_raise(tmp_path, monkeypatch):
    def check(audio, frames=None):
        monkeypatch.setattr(ca, "read_frames", lambda path: flashes() if frames is None else frames)
        path = write_wav(tmp_path / "a.wav", audio) if audio is not None else None
        return ca.check(Media(video_path="x.mp4", workdir="/tmp", audio_path=path)).error

    assert check(None) == "no audio"  # גם בלי ffmpeg (כמו ב-GitHub)
    monkeypatch.setattr(ca.shutil, "which", lambda name: None)
    assert check(beeps()) == "not installed: ffmpeg"
    monkeypatch.setattr(ca.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    assert check(np.zeros(RATE * 10, np.float32)) == "no audio"  # שקט מוחלט
    t = np.arange(RATE * 10) / RATE
    assert check((0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)) == "no audio"  # צפצוף אחיד
    assert check(beeps(), frames=flashes()[:20]) == "too few frames"  # סרטון של 2 שניות
    assert check(beeps(), frames=np.zeros((100, 8, 8), np.float32)) == "too few frames"  # תמונה שלא זזה
    assert check(beeps(seconds=2.0)) == "too short"  # קול של 2 שניות
    monkeypatch.setattr(ca, "np", None)
    assert check(beeps()) == "not installed: numpy"


def test_ffmpeg_trouble_is_an_error_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(ca.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    media = Media(video_path="x.mp4", workdir="/tmp", audio_path=write_wav(tmp_path / "a.wav", beeps()))

    class Done:  # ffmpeg "מחזיר" 40.5 פריימים של בתים: לוקחים רק פריימים שלמים
        stdout = bytes(ca.SIZE * ca.SIZE * 81 // 2)

    monkeypatch.setattr(ca.subprocess, "run", lambda *a, **k: Done())
    assert ca.read_frames("x.mp4").shape == (40, ca.SIZE, ca.SIZE)

    def broken(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", 60)

    monkeypatch.setattr(ca.subprocess, "run", broken)
    res = ca.check(media)
    assert res.fake_score is None and res.error.startswith("TimeoutExpired")


def test_avsync_is_experimental_and_measured_in_run_tests():
    assert "avsync" in pipeline.EXPERIMENTAL and "avsync" not in pipeline.CHECKS  # השופט לא רואה אותה
    res = CheckResult("avsync", None, 0.0, ["נמדד"], details={"peak": 0.42, "lag": -0.1})
    cols = run_tests.score_columns({"avsync": res})
    assert cols["avsync_peak"] == 0.42 and cols["avsync_lag"] == -0.1 and cols["avsync_corr0"] == ""


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")
def test_real_clip_flash_and_beep_together(tmp_path):
    """סרטון אמיתי של 10 שניות שנוצר כאן: הבהוב לבן וצפצוף באותם רגעים בדיוק."""
    events = "+".join(f"between(t,{s},{s + 0.2:.1f})" for s in EVENTS)
    video = tmp_path / "flash.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=black:size=160x120:rate=25:duration=10",
                    "-f", "lavfi", "-i", "sine=frequency=880:duration=10", "-filter_complex",
                    f"[0:v]drawbox=w=iw:h=ih:color=white:t=fill:enable='{events}'[v];"
                    f"[1:a]volume='if({events},1,0)':eval=frame[a]",
                    "-map", "[v]", "-map", "[a]", "-pix_fmt", "yuv420p", "-t", "10", str(video)], check=True)
    media = prepare(str(video))
    try:
        res = ca.check(media)
    finally:
        cleanup(media)
    assert res.error is None and res.fake_score is None
    assert res.details["peak"] > 0.5 and abs(res.details["lag"]) <= 0.2
