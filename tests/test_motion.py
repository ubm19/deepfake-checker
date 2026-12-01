"""בדיקות למנוע המתמטי (checker/check_motion.py) על פריימים סינתטיים שנוצרים כאן ב-numpy.

בלי סרטונים, בלי ffmpeg ובלי אינטרנט: את "הסרטון" בונים מתמונה אקראית שזזה בצורה ידועה,
ובודקים שהמתמטיקה מוצאת בדיוק את התנועה הזו.
"""
import numpy as np
import pytest

import run_tests
from checker import check_motion as cm
from checker.types import Media

S = cm.SIZE


def texture(seed=0, size=S + 40):
    """תמונה אקראית מטושטשת קצת (כמו מרקם אמיתי), בגודל קצת יותר גדול מפריים."""
    rng = np.random.default_rng(seed)
    img = rng.random((size, size)).astype(np.float32)
    kernel = np.ones(7) / 7
    img = np.apply_along_axis(lambda r: np.convolve(r, kernel, "same"), 0, img)
    img = np.apply_along_axis(lambda r: np.convolve(r, kernel, "same"), 1, img)
    return img * 255


def crop(img, x, y):
    """פריים שהוא חלון מתוך התמונה. להזיז את החלון = "להזיז את המצלמה"."""
    return img[10 + y:10 + y + S, 10 + x:10 + x + S]


def test_shift_between_finds_the_camera_move():
    img = texture()
    dx, dy = cm.shift_between(crop(img, 0, 0), crop(img, 5, 3))
    assert abs(abs(dx) - 5) < 0.2 and abs(abs(dy) - 3) < 0.2


def test_smooth_pan_has_no_jitter_but_shaky_hand_does():
    img = texture()
    smooth = np.stack([crop(img, i, 0) for i in range(12)])  # מצלמה שזזה פיקסל בכל פריים, בדיוק
    rng = np.random.default_rng(1)
    shaky = np.stack([crop(img, *rng.integers(0, 10, size=2)) for _ in range(12)])  # יד רועדת
    assert cm.camera_jitter(smooth) < 0.1
    assert cm.camera_jitter(shaky) > 2


def test_volatility_low_for_steady_change_high_for_irregular():
    img = texture()
    steady = np.stack([crop(img, i, 0) for i in range(12)])
    irregular = np.stack([crop(img, x, 0) for x in (0, 0, 6, 6, 7, 15, 15, 15, 16, 25, 25, 26)])
    assert cm.change_volatility(steady) < 0.05
    assert cm.change_volatility(irregular) > 0.5


def test_coherence_is_one_for_frozen_video():
    img = texture()
    frozen = np.stack([crop(img, 0, 0)] * 8)
    moving = np.stack([crop(img, 3 * i, 0) for i in range(8)])
    assert cm.max_coherence(frozen) == pytest.approx(1.0, abs=1e-4)
    assert cm.max_coherence(moving) < 0.95


def test_window_features_needs_enough_frames():
    img = texture()
    assert cm.window_features(np.stack([crop(img, 0, 0)] * 3)) is None
    features = cm.window_features(np.stack([crop(img, i, 0) for i in range(8)]))
    assert set(features) == {"jitter", "volatility", "coherence", "volatility_small"}


def test_small_volatility_d3_style():
    """תנועה קבועה = שינוי קבוע = אין "תאוצה". תנועה שעוצרת ונעה = יש."""
    img = texture()
    steady = np.stack([crop(img, 2 * i, 0) for i in range(12)])
    jerky = np.stack([crop(img, x, 0) for x in (0, 0, 6, 6, 7, 15, 15, 15, 16, 25, 25, 26)])
    assert cm.small_volatility(steady) < cm.small_volatility(jerky)


def test_combine_takes_the_median():
    windows = [{"jitter": 1.0, "volatility": 0.1, "coherence": 0.9},
               {"jitter": 50.0, "volatility": 0.2, "coherence": 0.8},  # קטע מוזר אחד
               {"jitter": 2.0, "volatility": 0.3, "coherence": 0.7}]
    assert cm.combine(windows) == {"jitter": 2.0, "volatility": 0.2, "coherence": 0.8}


def test_window_starts():
    assert cm.window_starts(None) == [0.0]
    assert cm.window_starts(2.5) == [0.0]  # סרטון קצר: קטע אחד מההתחלה
    assert cm.window_starts(10) == [2.0, 5.0, 8.0]
    assert cm.window_starts(600) == [18.0, 45.0, 72.0]  # רק 90 השניות הראשונות


def test_read_frames_turns_raw_bytes_into_frames(monkeypatch):
    """ffmpeg מוחלף בפונקציה שמחזירה 2.5 פריימים של בתים: לוקחים רק פריימים שלמים."""
    class Done:
        stdout = bytes(range(256)) * (S * S * 5 // 2 // 256)

    monkeypatch.setattr(cm.subprocess, "run", lambda *a, **k: Done())
    frames = cm.read_frames("x.mp4", 0.0)
    assert frames.shape == (2, S, S)
    assert frames.dtype == np.float32


def test_check_measures_without_a_score(monkeypatch):
    img = texture()
    monkeypatch.setattr(cm.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(cm, "read_frames", lambda path, start: np.stack([crop(img, i, 0) for i in range(12)]))
    res = cm.check(Media(video_path="x.mp4", workdir="/tmp", duration=10.0))
    assert res.fake_score is None and res.error is None  # בשלב הזה רק מודדים (חוק 3)
    assert res.details["windows"] == 3
    assert res.details["jitter"] < 0.1


def test_check_never_raises(monkeypatch):
    monkeypatch.setattr(cm.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def broken(path, start):
        raise OSError("disk full")

    monkeypatch.setattr(cm, "read_frames", broken)
    res = cm.check(Media(video_path="x.mp4", workdir="/tmp", duration=10.0))
    assert res.fake_score is None and "disk full" in res.error


def test_check_without_numpy(monkeypatch):
    """בשלב הסיכום ב-GitHub אין numpy: הבדיקה מדווחת "לא מותקן" ולא מפילה את run_tests."""
    monkeypatch.setattr(cm, "np", None)
    res = cm.check(Media(video_path="x.mp4", workdir="/tmp"))
    assert res.error == "not installed: numpy"


def test_check_without_ffmpeg(monkeypatch):
    monkeypatch.setattr(cm.shutil, "which", lambda name: None)
    res = cm.check(Media(video_path="x.mp4", workdir="/tmp"))
    assert res.error == "not installed: ffmpeg"


def test_check_too_short(monkeypatch):
    monkeypatch.setattr(cm.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(cm, "read_frames", lambda path, start: np.zeros((2, S, S), np.float32))
    res = cm.check(Media(video_path="x.mp4", workdir="/tmp", duration=1.0))
    assert res.error == "too few frames"


def test_run_tests_shows_the_numbers_and_compares_them():
    res = cm.CheckResult("motion", None, 0.0, ["נמדד"],
                         details={"jitter": 0.42, "volatility": 0.8, "coherence": 0.991})
    cols = run_tests.score_columns({"motion": res})
    assert cols["motion_jitter"] == 0.42 and cols["motion_coherence"] == 0.991
    assert "רעידות מצלמה 0.42" in run_tests.scores_line(cols)

    rows = [{"expected": "מזויף", "motion_jitter": 0.1}, {"expected": "מזויף", "motion_jitter": 0.2},
            {"expected": "אמיתי", "motion_jitter": 3.0}, {"expected": "אמיתי", "motion_jitter": ""}]
    lines = run_tests.compare_features(rows)
    assert lines[0].startswith("רעידות מצלמה: AUC 0.00 (נמוך יותר בזיופים, כוח הבחנה 1.00)")
