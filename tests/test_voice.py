"""בדיקות לחלק 3 של המנוע המתמטי (checker/check_voice.py), על "קולות" סינתטיים שנבנים כאן.

"קול אנושי" = צליל עם גובה שנודד קצת, רעש חדר והפסקות באורכים שונים.
"קול מלאכותי" = אותו צליל בדיוק בלי רעד, שקט מוחלט, והפסקות באורך זהה.
"""
import wave

import numpy as np
import pytest

import run_tests
from checker import check_voice as cv
from checker.types import CheckResult, Media

RATE = cv.RATE


def voice(seconds=10, f0=140.0, wobble=0.0, noise=0.0, gaps=(), gap_len=0.3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    f = f0 * (1 + wobble * np.sin(2 * np.pi * 5 * t) + wobble * rng.standard_normal(len(t)) * 0.3)
    phase = 2 * np.pi * np.cumsum(f) / RATE
    sig = sum(np.sin(k * phase) / k for k in range(1, 6)) * 0.3
    env = np.ones_like(t)
    lengths = gap_len if isinstance(gap_len, (list, tuple)) else [gap_len] * len(gaps)
    for g, length in zip(gaps, lengths):
        env[int(g * RATE):int((g + length) * RATE)] = 0
    return (sig * env + noise * rng.standard_normal(len(t))).astype(np.float32)


def write_wav(path, audio):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return str(path)


def test_read_wav_roundtrip(tmp_path):
    audio = voice(seconds=1)
    back = cv.read_wav(write_wav(tmp_path / "a.wav", audio))
    assert len(back) == len(audio) and np.abs(back - audio).max() < 1e-3


def test_noise_floor_and_digital_silence():
    room = voice(noise=0.01, gaps=(1, 3, 5), gap_len=0.5)
    studio = voice(noise=0.0, gaps=(1, 3, 5), gap_len=0.5)
    assert cv.noise_floor_db(cv.frame_rms(room)) > -40  # בחדר יש רעש, גם בהפסקות
    assert cv.noise_floor_db(cv.frame_rms(studio)) < -100  # שקט מוחלט
    assert cv.digital_silence(cv.frame_rms(studio)) > 0.1
    assert cv.digital_silence(cv.frame_rms(room)) == 0.0


def test_pause_regularity_even_vs_uneven():
    even = cv.pause_lengths(cv.frame_rms(voice(gaps=(1, 3, 5, 7), gap_len=0.3)))
    uneven = cv.pause_lengths(cv.frame_rms(voice(gaps=(1, 3, 5, 7), gap_len=[0.15, 0.6, 0.25, 0.9])))
    assert len(even) == 4 and len(uneven) == 4
    assert cv.pause_regularity(even) < 0.05 < 0.3 < cv.pause_regularity(uneven)
    assert cv.pause_regularity([10, 12]) is None  # פחות מ-3 הפסקות: אין מספיק מידע


def test_pitch_track_finds_the_pitch_and_the_wobble():
    steady = cv.pitch_track(voice(seconds=3, f0=150))
    assert abs(np.median(steady) - 150) < 5
    assert cv.pitch_jitter(steady) < 0.005
    shaky = cv.pitch_track(voice(seconds=3, f0=150, wobble=0.03, seed=1))
    assert cv.pitch_jitter(shaky) > cv.pitch_jitter(steady)
    assert cv.pitch_jitter(np.array([150.0] * 5)) is None  # מעט מדי מסגרות


def test_spectrum_numbers():
    tone = voice(seconds=2)
    hiss = np.random.default_rng(0).standard_normal(2 * RATE).astype(np.float32) * 0.1
    high_tone, flat_tone = cv.spectrum_numbers(tone)
    high_hiss, flat_hiss = cv.spectrum_numbers(hiss)
    assert high_tone < 0.01 and high_hiss > 0.4  # רעש לבן: חצי מהאנרגיה מעל 4kHz
    assert flat_tone < 0.05 < 0.3 < flat_hiss


def test_check_measures_without_a_score(tmp_path):
    path = write_wav(tmp_path / "v.wav", voice(noise=0.01, gaps=(1, 3, 5), gap_len=[0.2, 0.5, 0.3]))
    res = cv.check(Media(video_path="x.mp4", workdir="/tmp", audio_path=path))
    assert res.fake_score is None and res.error is None  # רק מודדים (חוק 3)
    assert set(res.details) >= {"noise_floor", "digital_silence", "pause_regularity", "pitch_jitter",
                                "high_band", "flatness"}


def test_check_errors_never_raise(tmp_path, monkeypatch):
    assert cv.check(Media(video_path="x.mp4", workdir="/tmp")).error == "no audio"
    short = write_wav(tmp_path / "s.wav", voice(seconds=1))
    assert cv.check(Media(video_path="x.mp4", workdir="/tmp", audio_path=short)).error == "too short"
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    assert cv.check(Media(video_path="x.mp4", workdir="/tmp", audio_path=str(bad))).error
    monkeypatch.setattr(cv, "np", None)
    assert cv.check(Media(video_path="x.mp4", workdir="/tmp", audio_path=short)).error == "not installed: numpy"


def test_run_tests_shows_voice_numbers():
    res = CheckResult("voice", None, 0.0, ["נמדד"], details={"noise_floor": -42.5, "pitch_jitter": 0.012})
    cols = run_tests.score_columns({"voice": res})
    assert cols["voice_noise_floor"] == -42.5 and cols["voice_pause_regularity"] == ""
    assert "רעש רקע (dB) -42.5" in run_tests.scores_line(cols)
