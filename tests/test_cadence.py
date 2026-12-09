"""בדיקות למנוע המתמטי, חלק 5: קצב הפריימים (checker/check_cadence.py).

רוב הבדיקות על רשימות זמנים מומצאות, בלי ffmpeg (כמו ב-GitHub). הבדיקות עם ffmpeg יוצרות
סרטון קטן בתיקייה זמנית, ומדלגות כשאין ffmpeg.
"""
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import run_tests
from checker import check_cadence as cc
from checker.types import CheckResult, Media

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")


def constant(fps=30, seconds=10, gop=60):
    """קצב קבוע בדיוק ותמונת מפתח כל gop תמונות: כמו סרטון שקודד בשרת."""
    n = int(fps * seconds)
    return [i / fps for i in range(n)], [i % gop == 0 for i in range(n)]


def test_parse_packets_skips_what_is_not_a_packet():
    text = ("0.000000,K__\n0.080000,___,\nN/A,___\n\n0.040000,__\nside_data,Display Matrix\n"
            "0.120000,K_\n-0.040000,K_D\n0.160000,___,extra\n")
    pts, keys = cc.parse_packets(text)
    assert pts == [0.0, 0.08, 0.04, 0.12, 0.16]  # בלי N/A, בלי שורה ריקה, בלי side data ובלי D
    assert keys == [True, False, False, True, False]
    assert cc.parse_packets("") == ([], [])


def test_constant_rate_and_fixed_gop():
    numbers = cc.cadence_numbers(*constant())
    assert numbers["jitter"] == 0 and numbers["vfr_share"] == 0
    assert numbers["gop_seconds"] == pytest.approx(2.0) and numbers["gop_spread"] == 0
    assert numbers["fps_from_packets"] == pytest.approx(30.0) and numbers["n_frames"] == 300


def test_jittered_timestamps_and_keyframes():
    rng = np.random.default_rng(0)
    pts = [i / 30 + rng.normal(0, 0.003) for i in range(300)]  # רעד של 3 מילישניות, כמו טלפון
    keys = [i in (0, 41, 75, 160, 190, 270) for i in range(300)]  # תמונות מפתח לפי הסצנה
    numbers = cc.cadence_numbers(pts, keys)
    assert numbers["jitter"] > 0.03 and numbers["vfr_share"] > 0.3
    assert numbers["gop_spread"] > 0.2


def test_decode_order_is_sorted_first():
    pts, keys = constant()
    order = np.random.default_rng(1).permutation(len(pts))  # המנות מגיעות בסדר הפענוח
    shuffled = cc.cadence_numbers([pts[i] for i in order], [keys[i] for i in order])
    assert shuffled == cc.cadence_numbers(pts, keys)


def test_millisecond_rounding_is_not_jitter():
    """ב-WebM/MKV הזמנים מעוגלים למילישנייה: 60 תמונות בשנייה יוצאות 16 או 17 מילישניות."""
    pts, keys = constant(fps=60)
    numbers = cc.cadence_numbers([round(t, 3) for t in pts], keys)
    assert numbers["jitter"] == 0 and numbers["vfr_share"] == 0


def test_too_few_frames_and_keyframes():
    assert cc.cadence_numbers([0.0, 0.04, 0.08], [True, False, False]) is None
    assert cc.cadence_numbers([0.5] * 20, [False] * 20) is None  # אותה חותמת שוב ושוב
    pts, _ = constant()
    none = cc.cadence_numbers(pts, [False] * len(pts))
    assert none["gop_seconds"] is None and none["gop_spread"] is None and none["keyframes"] == 0
    two = cc.cadence_numbers(pts, [i in (0, 60) for i in range(len(pts))])
    assert two["gop_seconds"] == pytest.approx(2.0) and two["gop_spread"] is None


def test_only_the_first_90_seconds():
    numbers = cc.cadence_numbers(*constant(fps=25, seconds=120, gop=25))
    assert numbers["n_frames"] == 25 * cc.MAX_SECONDS


def _fake_ffprobe(monkeypatch, stdout=None, error=None):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if error:
            raise error
        return SimpleNamespace(stdout=stdout)

    monkeypatch.setattr(cc.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(cc.subprocess, "run", run)
    return calls


def test_check_measures_without_a_score(monkeypatch):
    pts, keys = constant()
    calls = _fake_ffprobe(monkeypatch, "".join(f"{t:.6f},{'K__' if k else '___'}\n" for t, k in zip(pts, keys)))
    res = cc.check(Media(video_path="x.mp4", workdir="/tmp"))
    assert res.fake_score is None and res.error is None  # רק מודדים (חוק 3)
    assert res.details["gop_seconds"] == pytest.approx(2.0) and res.details["jitter"] == 0
    assert len(calls) == 1 and calls[0][0] == "ffprobe" and "-read_intervals" in calls[0]


def test_check_errors_never_raise(monkeypatch):
    _fake_ffprobe(monkeypatch, "")
    assert cc.check(Media(video_path="x.mp4", workdir="/tmp")).error == "too few frames"
    _fake_ffprobe(monkeypatch, error=RuntimeError("ffprobe exploded"))
    res = cc.check(Media(video_path="x.mp4", workdir="/tmp"))
    assert res.fake_score is None and res.error == "RuntimeError: ffprobe exploded"
    _fake_ffprobe(monkeypatch, error=subprocess.TimeoutExpired("ffprobe", 30))
    assert cc.check(Media(video_path="x.mp4", workdir="/tmp")).error.startswith("TimeoutExpired")


def test_check_without_numpy_or_ffmpeg(monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: None)
    assert cc.check(Media(video_path="x.mp4", workdir="/tmp")).error == "not installed: ffmpeg"
    monkeypatch.setattr(cc, "np", None)
    assert cc.check(Media(video_path="x.mp4", workdir="/tmp")).error == "not installed: numpy"


def test_cadence_is_experimental_and_measured_in_run_tests():
    from checker import pipeline

    assert "cadence" in pipeline.EXPERIMENTAL and "cadence" not in pipeline.CHECKS  # השופט לא רואה אותה
    res = CheckResult("cadence", None, 0.0, ["נמדד"], details={"jitter": 0.07, "gop_seconds": 2.0})
    cols = run_tests.score_columns({"cadence": res})
    assert cols["cadence_jitter"] == 0.07 and cols["cadence_gop_seconds"] == 2.0 and cols["cadence_gop_spread"] == ""


def _make_video(path, vf=None):
    """סרטון בדיקה של 4 שניות, 25 תמונות בשנייה, תמונת מפתח כל 25 תמונות."""
    extra = ["-vf", vf] if vf else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25",
                    "-t", "4", *extra, "-c:v", "mpeg4", "-g", "25", str(path)], check=True)


@needs_ffmpeg
def test_real_constant_video(tmp_path):
    video = tmp_path / "constant.mp4"
    _make_video(video)
    res = cc.check(Media(video_path=str(video), workdir=str(tmp_path)))
    assert res.error is None and res.fake_score is None
    assert res.details["jitter"] == pytest.approx(0, abs=1e-3) and res.details["vfr_share"] == 0
    assert res.details["gop_seconds"] == pytest.approx(1.0, abs=0.05)


@needs_ffmpeg
def test_real_variable_rate_video(tmp_path):
    """כל תמונה חמישית נזרקת, ו-MKV שומר את הזמנים כמו שהם (קצב משתנה)."""
    video = tmp_path / "vfr.mkv"
    _make_video(video, vf="select='not(eq(mod(n\\,5)\\,3))'")
    res = cc.check(Media(video_path=str(video), workdir=str(tmp_path)))
    assert res.error is None and res.details["vfr_share"] > 0.1
