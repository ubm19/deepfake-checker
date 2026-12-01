"""בדיקות לחלק 2 של המנוע המתמטי (checker/check_color.py), על תמונות סינתטיות שנבנות כאן ב-numpy.

בלי סרטונים, בלי ffmpeg ובלי אינטרנט: לכל מספר בונים "סרטון" שבו ידוע מה התשובה.
"""
import numpy as np
import pytest

import run_tests
from checker import check_color as cc
from checker.types import CheckResult, Media

S = cc.SIZE


def solid(r, g, b, n=12):
    """סרטון של צבע אחיד."""
    frames = np.zeros((n, S, S, 3), np.float32)
    frames[...] = (r, g, b)
    return frames


def pink_image(seed=0, size=S + 40):
    """תמונה "טבעית": ההספק בכל תדר יורד כמו 1 חלקי התדר בריבוע (שיפוע 2-)."""
    rng = np.random.default_rng(seed)
    fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
    f = np.hypot(fy, fx)
    f[0, 0] = 1.0
    spectrum = (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))) / f
    img = np.fft.ifft2(spectrum).real
    return (img - img.min()) / (img.max() - img.min()) * 200 + 20


def test_ycbcr_gray_has_no_color():
    y, cb, cr = cc.to_ycbcr(solid(100, 100, 100))
    assert y.mean() == pytest.approx(100, abs=0.01)
    assert abs(cb).max() < 0.01 and abs(cr).max() < 0.01


def test_flicker_zero_when_steady_positive_when_blinking():
    y, _, _ = cc.to_ycbcr(solid(120, 120, 120))
    assert cc.flicker(y) == pytest.approx(0.0, abs=1e-6)
    blinking = solid(120, 120, 120)
    blinking[::2] += 20  # כל פריים שני בהיר יותר
    y, _, _ = cc.to_ycbcr(blinking)
    assert cc.flicker(y) > 0.03


def test_slow_fade_is_not_flicker():
    """שינוי איטי וחלק (שקיעה, דעיכה) לא אמור להיחשב הבהוב."""
    fade = np.stack([solid(50 + 5 * i, 50 + 5 * i, 50 + 5 * i, n=1)[0] for i in range(12)])
    y, _, _ = cc.to_ycbcr(fade)
    assert cc.flicker(y) < 0.01


def test_color_drift():
    frames = solid(100, 100, 100)
    frames[::2, ..., 0] += 30  # כל פריים שני אדום יותר
    _, cb, cr = cc.to_ycbcr(frames)
    assert cc.color_drift(cb, cr) > 3
    _, cb, cr = cc.to_ycbcr(solid(100, 100, 100))
    assert cc.color_drift(cb, cr) == pytest.approx(0.0, abs=1e-6)


def test_clip_fractions():
    frames = solid(0, 0, 0)
    frames[:, : S // 4] = 255  # רבע מהתמונה לבן שרוף, השאר שחור
    bright, dark = cc.clip_fractions(frames)
    assert bright == pytest.approx(0.25) and dark == pytest.approx(0.75)


def test_chroma_and_saturation():
    assert cc.saturation(solid(90, 90, 90)) == pytest.approx(0.0)
    assert cc.saturation(solid(250, 0, 0)) > 0.99
    _, cb, cr = cc.to_ycbcr(solid(90, 90, 90))
    assert cc.chroma_p95(cb, cr) < 0.01
    _, cb, cr = cc.to_ycbcr(solid(250, 0, 0))
    assert cc.chroma_p95(cb, cr) > 100


def test_spectral_slope_of_natural_like_image_is_about_minus_two():
    img = pink_image()[:S, :S]
    assert cc.spectral_slope(img) == pytest.approx(-2.0, abs=0.35)
    smooth = img.copy()
    for _ in range(3):  # טשטוש = פחות פרטים קטנים = שיפוע תלול יותר
        smooth = (smooth + np.roll(smooth, 1, 0) + np.roll(smooth, 1, 1) + np.roll(smooth, (1, 1), (0, 1))) / 4
    assert cc.spectral_slope(smooth) < cc.spectral_slope(img) - 0.5


def test_boiling_finds_a_boiling_wall_even_when_the_camera_moves():
    big = pink_image(seed=3)
    big[:, : (S + 40) // 2] = 128.0  # חצי שמאל: "קיר" שטוח לגמרי
    rng = np.random.default_rng(4)
    calm, boil = [], []
    for i in range(10):
        frame = big[10:10 + S, 10 + i:10 + i + S].copy()  # המצלמה זזה פיקסל ימינה בכל פריים
        calm.append(frame)
        boiled = frame.copy()
        wall = S // 2 - 10 - i  # איפה הקיר נגמר בפריים הזה (הוא זז שמאלה כשהמצלמה זזה ימינה)
        boiled[:, :wall] += rng.normal(0, 6, size=(S, wall))  # כל הקיר "רותח"
        boil.append(boiled)
    assert cc.boiling(np.stack(calm)) < 0.5
    assert cc.boiling(np.stack(boil)) > 3


def test_bits_per_pixel():
    meta = {"streams": [{"codec_type": "video", "width": 720, "height": 1280, "avg_frame_rate": "30/1",
                         "bit_rate": "1382400"}]}
    assert cc.bits_per_pixel(meta) == pytest.approx(0.05)
    assert cc.bits_per_pixel({}) is None
    assert cc.bits_per_pixel({"streams": [{"codec_type": "video", "width": 720}]}) is None


def test_window_features_has_all_numbers():
    frames = np.stack([np.repeat(pink_image()[:S, i:i + S, None], 3, axis=2) for i in range(8)])
    features = cc.window_features(frames)
    assert set(features) == {"flicker", "drift", "bright_clip", "dark_clip", "chroma_p95", "saturation",
                             "boiling", "spectral_slope"}
    assert cc.window_features(frames[:3]) is None


def test_check_measures_without_a_score(monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    frames = np.stack([np.repeat(pink_image()[:S, i:i + S, None], 3, axis=2) for i in range(8)])
    monkeypatch.setattr(cc, "read_rgb", lambda path, start: frames)
    res = cc.check(Media(video_path="x.mp4", workdir="/tmp", duration=10.0))
    assert res.fake_score is None and res.error is None  # רק מודדים (חוק 3)
    assert res.details["windows"] == 3 and "boiling" in res.details


def test_check_never_raises(monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def broken(path, start):
        raise ValueError("bad frames")

    monkeypatch.setattr(cc, "read_rgb", broken)
    res = cc.check(Media(video_path="x.mp4", workdir="/tmp", duration=10.0))
    assert res.fake_score is None and "bad frames" in res.error


def test_check_without_numpy_or_ffmpeg(monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: None)
    assert cc.check(Media(video_path="x.mp4", workdir="/tmp")).error == "not installed: ffmpeg"
    monkeypatch.setattr(cc, "np", None)
    assert cc.check(Media(video_path="x.mp4", workdir="/tmp")).error == "not installed: numpy"


def test_run_tests_shows_color_numbers():
    res = CheckResult("color", None, 0.0, ["נמדד"], details={"flicker": 0.01, "boiling": 2.5, "bpp": 0.05})
    cols = run_tests.score_columns({"color": res})
    assert cols["color_flicker"] == 0.01 and cols["color_boiling"] == 2.5 and cols["color_bpp"] == 0.05
    assert cols["color_saturation"] == ""
    line = run_tests.scores_line(cols)
    assert "הבהוב בהירות 0.01" in line and "רתיחה באזורים שטוחים 2.5" in line
    assert "רוויה" not in line  # מספר שלא נמדד לא מוצג
