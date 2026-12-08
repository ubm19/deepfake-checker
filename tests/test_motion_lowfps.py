"""שני באגים במנוע המתמטי (מ-PR #53): סרטון איטי (פחות מ-12 תמונות בשנייה) ופריימים שטוחים (שחור).

1. ffmpeg התבקש תמיד ל-12 פריימים בשנייה, אז בסרטון של תמונה בשנייה כל תמונה הוכפלה 12 פעמים,
   והדמיון בין פריימים צמודים יצא 1.0 בדיוק, כמו אצל AI. עכשיו מבקשים לכל היותר את הקצב של הסרטון.
2. שני פריימים שחורים זהים קיבלו דמיון 0 (חלוקה בכמעט אפס). עכשיו זוג כזה לא נספר בכלל.
"מבחן הזהב": סרטון רגיל מקבל בדיוק אותה פקודה ואותם מספרים כמו קודם, כי המוח אומן עליהם.
"""
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from checker import check_color as cc
from checker import check_motion as cm
from checker import preprocess
from checker.types import Media

S = cm.SIZE
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")


def meta(avg=None, r=None):
    """פלט של ffprobe עם ערוץ וידאו אחד (ו-None = השדה חסר)."""
    video = {"codec_type": "video"}
    video.update({k: v for k, v in (("avg_frame_rate", avg), ("r_frame_rate", r)) if v is not None})
    return {"streams": [video]}


@pytest.mark.parametrize("metadata, expected", [
    (meta("1/1"), 1.0), (meta("5/1"), 5.0), (meta("1199/100"), 11.99),  # איטי: הקצב של הסרטון
    (meta("12/1"), 12), (meta("25/1"), 12), (meta("30000/1001"), 12),  # רגיל: 12, כמו תמיד
    (meta("0/0", "5/1"), 5.0),  # אין ממוצע: לוקחים את r_frame_rate
    (meta("0/0", "0/0"), 12), (meta("abc"), 12), (meta(), 12), ({}, 12), (None, 12),  # לא ידוע: 12
])
def test_sample_fps_from_metadata(metadata, expected):
    assert cm.sample_fps(metadata) == expected


def golden_frames():
    """"סרטון רגיל" קבוע: מרקם אקראי (זרע קבוע), מצלמה שזזה קצת בכל פריים, ורעש קטן."""
    rng = np.random.default_rng(2026)
    big = rng.random((S + 40, S + 40))
    kernel = np.ones(7) / 7
    big = np.apply_along_axis(lambda row: np.convolve(row, kernel, "same"), 0, big)
    big = np.apply_along_axis(lambda row: np.convolve(row, kernel, "same"), 1, big)
    big = (big - big.min()) / (big.max() - big.min()) * 200 + 20
    path = np.cumsum(rng.integers(-2, 3, size=(14, 2)), axis=0) + 20
    frames = [big[y:y + S, x:x + S] + rng.normal(0, 3, size=(S, S)) for x, y in path]
    gray = np.clip(np.stack(frames), 0, 255).astype(np.uint8)
    g = gray.astype(np.float32)
    rgb = np.stack([g, g * 0.5 + 60, 255 - g], axis=-1).astype(np.uint8)  # שלושה ערוצים שונים
    return gray, rgb


def test_golden_numbers_did_not_change():
    """המספרים חושבו עם הקוד הישן, לפני התיקון. אם משהו כאן זז, המוח רואה מספרים אחרים."""
    gray, rgb = golden_frames()
    assert cm.window_features(gray.astype(np.float32)) == pytest.approx(
        {"jitter": 3.491889852646521, "volatility": 0.3153297007083893, "coherence": 0.9617463946342468,
         "volatility_small": 2.0607407093048096}, rel=1e-6)
    assert cc.window_features(rgb.astype(np.float32)) == pytest.approx(
        {"flicker": 5.4863758e-05, "drift": 0.014454721109655485, "bright_clip": 0.0, "dark_clip": 0.0,
         "chroma_p95": 43.85364532470703, "saturation": 0.3050856292247772, "boiling": 1.6169803142547607,
         "spectral_slope": -2.580127187583423}, rel=1e-6)


def run_checks(monkeypatch, metadata):
    """מריץ את בדיקת התנועה והצבע עם ffmpeg מזויף. מחזיר (תנועה, צבע, הפקודות ש-ffmpeg קיבל)."""
    gray, rgb = golden_frames()
    calls = []

    def fake_ffmpeg(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(stdout=rgb.tobytes() if "rgb24" in cmd else gray.tobytes())

    monkeypatch.setattr(subprocess, "run", fake_ffmpeg)
    for module in (cm, cc):
        monkeypatch.setattr(module.shutil, "which", lambda program: "/usr/bin/ffmpeg")
    media = Media(video_path="x.mp4", workdir="/tmp", duration=10.0, metadata=metadata)
    motion, color = cm.check(media), cc.check(media)
    for res in (motion, color):
        res.details.pop("seconds", None)
    return motion, color, calls


@pytest.mark.parametrize("metadata", [meta("30/1"), meta("24000/1001"), meta("12/1"), {}])
def test_normal_video_gets_the_same_command_and_numbers(monkeypatch, metadata):
    motion, color, calls = run_checks(monkeypatch, metadata)
    old = ["ffmpeg", "-v", "error", "-ss", "{t}", "-i", "x.mp4", "-t", "2.00", "-vf"]
    expected = [[a.format(t=t) for a in old] + ["fps=12,scale=256:256,format=gray", "-f", "rawvideo", "-"]
                for t in ("2.00", "5.00", "8.00")]
    expected += [[a.format(t=t) for a in old] + ["fps=12,scale=256:256", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
                 for t in ("2.00", "5.00", "8.00")]
    assert calls == expected  # אות באות כמו לפני התיקון
    assert motion.details == {"jitter": 3.4919, "volatility": 0.3153, "coherence": 0.9617,
                              "volatility_small": 2.0607, "windows": 3}
    assert color.details == {"flicker": 0.0001, "drift": 0.0145, "bright_clip": 0.0, "dark_clip": 0.0,
                             "chroma_p95": 43.8536, "saturation": 0.3051, "boiling": 1.617,
                             "spectral_slope": -2.5801, "bpp": None, "windows": 3}


@pytest.mark.parametrize("avg, text", [("5/1", "fps=5,"), ("1199/100", "fps=11.99,")])
def test_slow_video_asks_ffmpeg_for_its_own_rate(monkeypatch, avg, text):
    _motion, _color, calls = run_checks(monkeypatch, meta(avg))
    assert len(calls) == 6 and all(any(a.startswith(text) for a in cmd) for cmd in calls)


def test_flat_pairs_are_ignored():
    gray, _rgb = golden_frames()
    moving = gray[:6].astype(np.float32)
    black = np.zeros((4, S, S), np.float32)
    # פתיחה שחורה: הזוגות השחורים לא נספרים, לא כ-0 (הבאג) ולא כ-1.0 (שהיה דוחף לכיוון AI)
    assert cm.max_coherence(np.concatenate([black, moving])) == cm.max_coherence(moving)
    for color in (0, 128, 255):  # רק שחור, אפור או לבן: אין שום זוג למדוד
        assert cm.max_coherence(np.full((8, S, S), color, np.float32)) is None
    black = cm.window_features(np.zeros((8, S, S), np.float32))
    assert black["coherence"] is None and black["jitter"] is not None
    # החציון על פני הקטעים מדלג על None. כל הקטעים None = None (ולא NaN, שאי אפשר לשמור)
    windows = [black, {**black, "coherence": 0.9}, {**black, "coherence": 0.8}]
    assert cm.combine(windows)["coherence"] == 0.85
    json.dumps(cm.combine([black, black]), allow_nan=False)
    assert cm.combine([black, black])["coherence"] is None


@pytest.mark.parametrize("metadata, words", [
    ({"streams": [{"codec_type": "audio"}]}, "אין תמונה"),  # קובץ של קול בלבד
    (meta("1/1"), "מעט מדי תמונות"),  # סרטון של תמונה בשנייה
    ({}, "קצר מדי"),  # לא ידוע: ההסבר הישן
])
def test_too_few_frames_reason(monkeypatch, metadata, words):
    for module in (cm, cc):
        monkeypatch.setattr(module.shutil, "which", lambda program: "/usr/bin/ffmpeg")
    monkeypatch.setattr(cm, "read_frames", lambda path, start, **kw: np.zeros((0, S, S), np.float32))
    monkeypatch.setattr(cc, "read_rgb", lambda path, start, **kw: np.zeros((0, S, S, 3), np.float32))
    media = Media(video_path="x.m4a", workdir="/tmp", duration=3.0, metadata=metadata)
    for res in (cm.check(media), cc.check(media)):
        assert res.error == "too few frames" and words in res.reasons[0]


@needs_ffmpeg
def test_real_slow_clips(tmp_path):
    """תמונת הבדיקה של ffmpeg, זזה כמו מצלמה, ב-5 תמונות בשנייה וב-1 תמונה בשנייה."""
    results = {}
    for rate in (5, 1):
        path = str(tmp_path / f"slow_{rate}.mp4")
        pan = f"testsrc=size=320x240:rate={rate},crop=160:120:'mod(t*37,160)':'mod(t*23,120)'"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", pan, "-t", "4", "-c:v", "mpeg4", path],
                       check=True)
        media = preprocess.prepare(path)
        try:
            results[rate] = (cm.read_frames(path, 0.0), cm.check(media))  # read_frames בלי קצב = הדרך הישנה
        finally:
            preprocess.cleanup(media)
    old_frames, slow = results[5]
    assert cm.max_coherence(old_frames) == pytest.approx(1.0, abs=1e-4)  # הבאג: פריימים כפולים
    assert slow.error is None and slow.details["coherence"] < 0.99  # עכשיו: התנועה האמיתית
    _old, very_slow = results[1]  # תמונה בשנייה: 2 תמונות בקטע, מעט מדי. "אין מידע", לא "AI"
    assert very_slow.error == "too few frames" and "מעט מדי תמונות" in very_slow.reasons[0]
