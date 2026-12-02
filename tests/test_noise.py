"""בדיקות למנוע המתמטי, חלק 4: הרעש של המצלמה. בלי סרטונים: תמונות מספרים מומצאות."""
import numpy as np
import pytest

import run_tests
from checker import check_noise as cn
from checker.types import CheckResult, Media

S = cn.SIZE


def rng():
    return np.random.default_rng(0)


def ramp():
    """תמונה שמשתנה בהדרגה מכהה (20) לבהיר (230), משמאל לימין. בלי פרטים, רק בהירות."""
    return np.tile(np.linspace(20, 230, S, dtype=np.float32), (S, 1))


def scene():
    """תמונה "חלקה" עם קצת מבנה, כדי שאפשר יהיה למדוד תזוזת מצלמה."""
    yy, xx = np.indices((S, S))
    return (128 + 40 * np.sin(xx / 9.0) * np.cos(yy / 13.0)).astype(np.float32)


def test_highpass_removes_smooth_image():
    resid, local = cn.highpass(ramp())
    assert np.abs(resid).max() < 1e-3  # ממוצע של 3x3 משאיר שיפוע ישר בדיוק כמו שהוא: אין "רעש"
    assert resid.shape == local.shape == (S - 2, S - 2)


def test_noise_level_of_white_noise():
    frame = (128 + rng().normal(0, 4, (S, S))).astype(np.float32)
    numbers = cn.frame_numbers(frame)
    # אחרי שמורידים את ממוצע ה-3x3, נשאר sqrt(8/9) מהרעש: 4 * 0.943 = 3.77
    assert numbers["level"] == pytest.approx(3.77, rel=0.08)
    assert numbers["kurtosis"] == pytest.approx(3.0, abs=0.3)  # פעמון (גאוסיאני)


def test_camera_noise_grows_with_brightness():
    """רעש פוטונים: השונות גדלה עם הבהירות. רעש קבוע: השיפוע בערך 0."""
    r = rng()
    shot = ramp() + r.normal(0, 1, (S, S)) * np.sqrt(0.5 * ramp())
    constant = ramp() + r.normal(0, 3, (S, S))
    assert cn.frame_numbers(shot.astype(np.float32))["nlf_slope"] == pytest.approx(0.5 * 8 / 9, rel=0.25)
    assert abs(cn.frame_numbers(constant.astype(np.float32))["nlf_slope"]) < 0.05


def test_flat_area_ignores_black_bars_and_prefers_no_side():
    """פסים שחורים (בלי רעש) לא נבחרים כ"שטוח". וגם: אזור רועש לא נראה פחות שטוח מאזור נקי."""
    frame = (128 + rng().normal(0, 4, (S, S))).astype(np.float32)
    frame[:, : S // 4] = 0  # פס שחור משמאל
    frame[:, S // 2:] = 128  # חצי ימין: קיר נקי לגמרי, בלי רעש
    mask = cn.flat_mask(frame)
    assert not mask[:, : S // 4 - 2].any()
    noisy = mask[:, S // 4 + 8: S // 2 - 8].mean()
    clean = mask[:, S // 2 + 8:].mean()
    assert noisy > 0.1 and clean > 0.1  # נבחרו גם מהרועש וגם מהנקי
    numbers = cn.frame_numbers(frame)
    assert 0.2 < numbers["clean_share"] < 0.9


def test_nlf_slope_needs_three_brightness_ranges():
    flat = (128 + rng().normal(0, 3, (S, S))).astype(np.float32)  # תחום בהירות אחד בלבד
    assert cn.frame_numbers(flat)["nlf_slope"] is None


def test_smooth_noise_has_positive_spatial_corr():
    r = rng()
    white = (128 + r.normal(0, 4, (S, S))).astype(np.float32)
    # רעש "מרוח": ממוצע של כל ריבוע 3x3 של רעש לבן (כמו מה שמסנן או דחיסה עושים)
    noise = r.normal(0, 12, (S + 2, S + 2))
    smeared = sum(noise[i:S + i, j:S + j] for i in range(3) for j in range(3)) / 9.0
    smooth = (128 + smeared).astype(np.float32)
    white_corr = cn.frame_numbers(white)["spatial_corr"]
    assert white_corr == pytest.approx(-1 / 6, abs=0.03)  # רעש לבן אחרי הורדת הממוצע: 1/6-
    assert cn.frame_numbers(smooth)["spatial_corr"] > white_corr + 0.2


def test_temporal_corr_same_noise_or_new_noise():
    r = rng()
    a = scene() + r.normal(0, 3, (S, S)).astype(np.float32)
    assert cn.temporal_corr(a, a.copy()) == pytest.approx(1.0, abs=1e-3)  # אותו רעש בדיוק
    b = scene() + r.normal(0, 3, (S, S)).astype(np.float32)
    assert abs(cn.temporal_corr(a, b)) < 0.05  # רעש חדש בכל פריים, כמו חיישן


def test_temporal_corr_follows_the_camera():
    """המצלמה זזה 5 פיקסלים, והרעש זז איתה (הדבקה של אותו פריים): המדידה מיישרת ומוצאת אותו."""
    a = scene() + rng().normal(0, 3, (S, S)).astype(np.float32)
    moved = np.roll(a, (0, 5), axis=(0, 1))
    assert cn.temporal_corr(a, moved) > 0.9


def test_window_features_and_combine():
    r = rng()
    frames = np.stack([scene() + r.normal(0, 3, (S, S)).astype(np.float32) for _ in range(8)])
    features = cn.window_features(frames)
    assert set(features) == {"level", "clean_share", "nlf_slope", "temporal_corr", "spatial_corr", "kurtosis"}
    assert features["nlf_slope"] is not None  # לתמונה הזו יש כמה תחומי בהירות
    assert cn.window_features(frames[:3]) is None  # מעט מדי פריימים
    combined = cn.combine([features, {**features, "nlf_slope": None}])
    assert combined["nlf_slope"] == round(features["nlf_slope"], 4)  # None לא מקלקל את החציון


def test_check_measures_without_a_score(monkeypatch):
    monkeypatch.setattr(cn.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    r = rng()
    frames = np.stack([scene() + r.normal(0, 3, (S, S)).astype(np.float32) for _ in range(8)])
    monkeypatch.setattr(cn, "read_crop", lambda path, start: frames)
    res = cn.check(Media(video_path="x.mp4", workdir="/tmp", duration=10.0))
    assert res.fake_score is None and res.error is None  # רק מודדים (חוק 3)
    assert res.details["windows"] == 3 and "temporal_corr" in res.details


def test_small_video_gives_no_information(monkeypatch):
    """סרטון קטן מ-256x256: ffmpeg לא מחזיר פריימים, והתשובה היא "אין מידע", לא שגיאה שעפה."""
    monkeypatch.setattr(cn.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(cn, "read_crop", lambda path, start: np.zeros((0, S, S), dtype=np.float32))
    res = cn.check(Media(video_path="x.mp4", workdir="/tmp", duration=10.0))
    assert res.fake_score is None and res.error == "too few frames"


def test_check_never_raises(monkeypatch):
    monkeypatch.setattr(cn.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def broken(path, start):
        raise RuntimeError("ffmpeg exploded")

    monkeypatch.setattr(cn, "read_crop", broken)
    res = cn.check(Media(video_path="x.mp4", workdir="/tmp", duration=10.0))
    assert res.fake_score is None and "ffmpeg exploded" in res.error


def test_check_without_numpy_or_ffmpeg(monkeypatch):
    monkeypatch.setattr(cn.shutil, "which", lambda name: None)
    assert cn.check(Media(video_path="x.mp4", workdir="/tmp")).error == "not installed: ffmpeg"
    monkeypatch.setattr(cn, "np", None)
    assert cn.check(Media(video_path="x.mp4", workdir="/tmp")).error == "not installed: numpy"


def test_noise_is_experimental_and_shown_in_run_tests():
    from checker import pipeline

    assert "noise" in pipeline.EXPERIMENTAL and "noise" not in pipeline.CHECKS  # השופט לא רואה אותה
    res = CheckResult("noise", None, 0.0, ["נמדד"], details={"level": 2.5, "temporal_corr": 0.31})
    cols = run_tests.score_columns({"noise": res})
    assert cols["noise_level"] == 2.5 and cols["noise_temporal_corr"] == 0.31 and cols["noise_kurtosis"] == ""
    line = run_tests.scores_line(cols)
    assert "עוצמת הרעש 2.5" in line and "רעש שנשאר במקום 0.31" in line
