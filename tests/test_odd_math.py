"""המנוע המתמטי על קלט "מנוון": פריימים שחורים, קבועים, בודדים או זהים, וקול שקט לגמרי או קבוע.

בלי ffmpeg, בלי סרטונים ובלי אינטרנט, אז רצות גם ב-GitHub. הכלל: אף בדיקה לא זורקת שגיאה, וכל מספר
שנשמר ב-details הוא מספר סופי (לא NaN ולא אינסוף) או None ("אין מידע").
המקרים הרגילים (תנועה ידועה, רעש ידוע, קול "אנושי") כבר נבדקים ב-test_motion/color/noise/voice.
"""
import json
import math
import wave

import numpy as np
import pytest

from checker import check_color as cc
from checker import check_motion as cm
from checker import check_noise as cn
from checker import check_voice as cv
from checker.types import Media

S = cm.SIZE
RATE = cv.RATE
KNOWN_ERRORS = (None, "too few frames")  # רק "אין מידע", לא שגיאה שעפה


def _texture():
    return (np.random.default_rng(0).random((S, S)) * 255).astype(np.float32)


# "סרטונים" של פריימים באפור (מספר פריימים, 256, 256)
FRAMES = {
    "black": np.zeros((12, S, S), np.float32),  # מסך שחור
    "gray": np.full((12, S, S), 128, np.float32),  # צבע אחיד
    "white": np.full((12, S, S), 255, np.float32),  # לבן "שרוף"
    "frozen": np.stack([_texture()] * 12),  # תמונה קפואה (12 פריימים זהים)
    "two_identical": np.stack([_texture()] * 2),
    "single": _texture()[None],
    "empty": np.zeros((0, S, S), np.float32),  # ffmpeg לא החזיר כלום
}


def _assert_clean(res):
    assert res.fake_score is None  # המנוע המתמטי רק מודד (חוק 3)
    assert res.error in KNOWN_ERRORS, res.error
    for key, value in res.details.items():
        assert value is None or math.isfinite(value), (key, value)
    json.dumps(res.details, allow_nan=False)  # בלי NaN, ובלי מספרים של numpy


@pytest.mark.parametrize("name", list(FRAMES))
def test_motion_color_and_noise_on_degenerate_frames(name, monkeypatch):
    frames = FRAMES[name]
    for module in (cm, cc, cn):
        monkeypatch.setattr(module.shutil, "which", lambda program: "/usr/bin/ffmpeg")
    monkeypatch.setattr(cm, "read_frames", lambda path, start: frames)
    monkeypatch.setattr(cc, "read_rgb", lambda path, start: np.repeat(frames[..., None], 3, axis=3))
    monkeypatch.setattr(cn, "read_crop", lambda path, start: frames)
    media = Media(video_path="x.mp4", workdir="/tmp", duration=10.0)
    results = [cm.check(media), cc.check(media), cn.check(media)]
    for res in results:
        _assert_clean(res)
    if len(frames) < cm.MIN_FRAMES:  # פריים אחד או שניים: אי אפשר למדוד תנועה, וזה נאמר בפשטות
        assert all(res.error == "too few frames" for res in results)


def test_bits_per_pixel_with_broken_numbers():
    """קצב פריימים 0/0, רוחב 0 או קצב נתונים "N/A" (כך ffprobe כותב כשאין): אין מידע, בלי חלוקה באפס."""
    def meta(**video):
        return {"streams": [{"codec_type": "video", "width": 720, "height": 1280, "avg_frame_rate": "30/1",
                             "bit_rate": "1000000", **video}]}

    assert cc.bits_per_pixel(meta()) is not None
    assert cc.bits_per_pixel(meta(avg_frame_rate="0/0")) is None
    assert cc.bits_per_pixel(meta(width=0)) is None
    assert cc.bits_per_pixel(meta(bit_rate="N/A")) is None


def _wav(tmp_path, audio):
    path = str(tmp_path / "a.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def test_muted_audio_has_no_spectrum_numbers_instead_of_nan(tmp_path):
    """היה באג: קול שכולו אפסים (סרטון מושתק) נתן NaN ב"אנרגיה מעל 4kHz" וב"שטיחות"."""
    assert cv.spectrum_numbers(np.zeros(3 * RATE, np.float32)) == (None, None)
    res = cv.check(Media(video_path="x.mp4", workdir="/tmp", audio_path=_wav(tmp_path, np.zeros(3 * RATE))))
    assert res.error is None and res.fake_score is None
    assert res.details["digital_silence"] == 1.0  # השקט עצמו עדיין נמדד
    assert res.details["high_band"] is None and res.details["flatness"] is None
    json.dumps(res.details, allow_nan=False)


def test_steady_beep_gets_real_numbers():
    """היה באג: צפצוף קבוע של 1000Hz חוזר על עצמו בדיוק, כל המסגרות באותה עוצמה, ואף אחת לא
    "מעל החציון". יצא NaN. עכשיו: צליל נקי = מעט אנרגיה גבוהה ושטיחות קרובה ל-0."""
    t = np.arange(3 * RATE) / RATE
    beep = (np.round(np.sin(2 * np.pi * 1000 * t) * 16000) / 32768).astype(np.float32)
    high, flatness = cv.spectrum_numbers(beep)
    assert high < 0.01 and flatness < 0.05
    beep_then_silence = np.concatenate([beep, np.zeros(RATE, np.float32)])  # צפצוף ואחריו שקט
    numbers = cv.measure(beep_then_silence)
    assert numbers["high_band"] < 0.01 and numbers["flatness"] < 0.05
    assert all(v is None or math.isfinite(v) for v in numbers.values())


@pytest.mark.parametrize("audio", [
    np.zeros(100, np.float32),  # פחות ממסגרת אחת
    np.full(3 * RATE, 0.3, np.float32),  # זרם ישר (DC), בלי שום צליל
    np.where(np.arange(3 * RATE) == RATE, 0.9, 0.0).astype(np.float32),  # "קליק" אחד בתוך שקט
], ids=["tiny", "dc", "one_click"])
def test_odd_audio_never_gives_nan(audio):
    high, flatness = cv.spectrum_numbers(audio)
    assert all(v is None or math.isfinite(v) for v in (high, flatness))
