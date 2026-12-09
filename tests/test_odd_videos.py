"""קבצים "מוזרים אבל אמיתיים": אף בדיקה לא נופלת, לא מחזירה NaN, ואף קובץ לא יוצא אדום.

בלי אינטרנט ובלי סרטונים בגיט: ffmpeg יוצר כאן קבצים קטנים (תמונת הבדיקה של ffmpeg עצמו) בתיקייה
זמנית, והבדיקות מדלגות כשאין ffmpeg (כמו ב-GitHub). מודל התמלול וה-OCR מוחלפים במזויפים, כדי
שלא יורד שום מודל מהאינטרנט, וגם המפתחות של Sightengine נמחקים.
"""
import csv
import io
import json
import math
import shutil
import subprocess

import pytest

import run_tests
from checker import check_content, check_watermark, pipeline
from checker.check_source import metadata_hints
from checker.judge import YELLOW
from checker.types import CheckResult

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")

PICTURE = ["-f", "lavfi", "-i", "testsrc=size=160x120:rate=25"]
TONE = ["-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100"]
MPEG4 = ["-c:v", "mpeg4"]

# שם הקובץ -> איך ffmpeg יוצר אותו. כולם קטנים וקצרים, כדי שכל הקובץ ירוץ בכמה שניות
ODD_FILES = {
    "single_frame.mp4": PICTURE + ["-frames:v", "1"] + MPEG4,  # תמונה אחת בלבד
    "very_short.mp4": PICTURE + TONE + ["-t", "0.4"] + MPEG4 + ["-c:a", "aac"],  # פחות מחצי שנייה
    "vertical.mp4": ["-f", "lavfi", "-i", "testsrc=size=360x640:rate=30"] + TONE + ["-t", "3"] + MPEG4
                    + ["-c:a", "aac"],  # עומד, כמו בטיקטוק
    "tiny_32x32.mp4": ["-f", "lavfi", "-i", "testsrc=size=32x32:rate=25", "-t", "3"] + MPEG4,  # זעיר
    "odd_101x77.mp4": ["-f", "lavfi", "-i", "testsrc=size=101x77:rate=25", "-t", "3"] + MPEG4,  # מידות אי-זוגיות
    "no_audio.mp4": PICTURE + ["-t", "3"] + MPEG4,  # בלי ערוץ קול בכלל
    # ערוץ קול שכולו אפסים (סרטון מושתק). pcm ולא aac, כדי שהשקט יהיה אפס מוחלט בכל גרסה של ffmpeg
    "digital_silence.mkv": PICTURE + ["-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "3"] + MPEG4
                           + ["-c:a", "pcm_s16le"],
    "one_fps.mp4": ["-f", "lavfi", "-i", "testsrc=size=160x120:rate=1", "-t", "3.3"] + MPEG4,  # תמונה בשנייה
    "black_screen.mp4": ["-f", "lavfi", "-i", "color=black:size=160x120:rate=25"] + TONE + ["-t", "3"] + MPEG4
                        + ["-c:a", "aac"],  # מסך שחור עם קול (כמו הקלטה שהועלתה כסרטון)
    "audio_only.m4a": TONE + ["-t", "3", "-c:a", "aac"],  # קול בלי תמונה: עדיין נבדק
}


def make(tmp_path, name, args=None):
    path = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", *(args or ODD_FILES[name]), str(path)], check=True)
    return str(path)


def make_rotated(tmp_path):
    """סרטון "שוכב" (160x120) עם הוראה לסובב ב-90 מעלות, כמו סרטון עומד מאייפון."""
    plain = make(tmp_path, "plain.mp4", PICTURE + ["-t", "3"] + MPEG4)
    path = str(tmp_path / "rotated.mp4")
    # ffmpeg 6 ומעלה: -display_rotation. ffmpeg ישן (כמו ב-Colab): תגית rotate
    for args in (["-display_rotation", "90", "-i", plain, "-c", "copy"],
                 ["-i", plain, "-c", "copy", "-metadata:s:v:0", "rotate=90"]):
        if subprocess.run(["ffmpeg", "-v", "error", "-y", *args, path], capture_output=True).returncode == 0:
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
                                   capture_output=True, text=True).stdout
            if "rotat" in probe:
                return path
    pytest.skip("ה-ffmpeg הזה לא יודע לכתוב סיבוב")


class _NoSpeech:
    """במקום Whisper (שצריך להוריד מודל): "תמלול" שלא שומע כלום."""

    def transcribe(self, audio, beam_size=1):
        assert audio.ndim == 1  # הקול נקרא כמו באמת (check_content._load_wav)
        return [], None


class _NoText:
    """במקום ה-OCR: לא מוצא טקסט. החיתוך והגדלת הפינות של תמונות מוזרות עדיין רצים באמת."""
    txts = scores = boxes = ()


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.delenv("SIGHTENGINE_API_USER", raising=False)
    monkeypatch.delenv("SIGHTENGINE_API_SECRET", raising=False)
    monkeypatch.setattr(check_content, "_get_model", lambda: _NoSpeech())
    monkeypatch.setattr(check_watermark, "REQUIRES", ("cv2",))
    monkeypatch.setattr(check_watermark, "_get_engine", lambda: lambda image: _NoText())


def _numbers(value):
    """כל המספרים שבתוך details (גם בתוך רשימות ומילונים)."""
    if isinstance(value, dict):
        for v in value.values():
            yield from _numbers(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _numbers(v)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield value


def assert_safe(verdict, results):
    """הכללים לכל קובץ מוזר: צהוב (אין ראיות), ציונים ומספרים תקינים, ואפשר לשמור את הכול."""
    assert verdict.color == YELLOW  # חוק 3: קובץ מוזר הוא לא ראיה לזיוף (ובלי Sightengine אין ירוק)
    for name, res in results.items():
        assert isinstance(res, CheckResult), name
        assert res.fake_score is None or (math.isfinite(res.fake_score) and 0 <= res.fake_score <= 1), name
        assert all(math.isfinite(x) for x in _numbers(res.details)), (name, res.details)
        json.dumps(res.details, allow_nan=False)  # בלי NaN, ובלי מספרים של numpy שאי אפשר לשמור
    # וגם השורה בטבלה של run_tests.py (results.csv): בלי nan, שמקלקל את חישובי ה-AUC
    cols = run_tests.score_columns(results)
    assert not [k for k, v in cols.items() if isinstance(v, float) and not math.isfinite(v)]
    csv.DictWriter(io.StringIO(), fieldnames=list(cols)).writerow(cols)


@needs_ffmpeg
@pytest.mark.parametrize("experimental", ["", "noise"])
@pytest.mark.parametrize("name", list(ODD_FILES))
def test_odd_file_is_checked_safely(name, experimental, tmp_path, offline, monkeypatch):
    monkeypatch.setenv("EXPERIMENTAL_CHECKS", experimental)  # עם בדיקת הרעש הניסיונית ובלעדיה
    path = make(tmp_path, name)
    verdict, results = pipeline.analyze(path, frames_dir=str(tmp_path / "frames"))
    assert set(results) >= set(pipeline.CHECKS) | set(pipeline.AFTER)
    assert ("noise" in results) == (experimental == "noise")
    assert_safe(verdict, results)


@needs_ffmpeg
def test_rotated_phone_video_is_portrait(tmp_path, offline):
    """היה באג: סרטון עומד מהטלפון (שמור כשוכב, עם סיבוב) נרשם בפרטי הקובץ כ-landscape."""
    verdict, results = pipeline.analyze(make_rotated(tmp_path))
    assert_safe(verdict, results)
    meta = results["source"].details["file_meta"]
    assert meta["resolution"] == "160x120"  # כמו שכתוב בקובץ
    assert meta["orientation"] == "portrait"  # כמו שרואים אותו


def _probe(rotation=None, rotate_tag=None, width=1920, height=1080):
    video = {"codec_type": "video", "width": width, "height": height, "tags": {}}
    if rotation is not None:
        video["side_data_list"] = [{"side_data_type": "Display Matrix", "rotation": rotation}]
    if rotate_tag is not None:
        video["tags"]["rotate"] = rotate_tag
    return {"streams": [video], "format": {"duration": "13.4"}}


def test_rotation_from_ffprobe_new_and_old():
    """ffprobe חדש כותב rotation ב-side_data_list, וישן (Colab) גם תגית rotate. בלי ffmpeg."""
    assert metadata_hints(_probe(rotation=-90))["orientation"] == "portrait"  # אייפון
    assert metadata_hints(_probe(rotation=90))["orientation"] == "portrait"
    assert metadata_hints(_probe(rotate_tag="90"))["orientation"] == "portrait"  # ffprobe ישן
    assert metadata_hints(_probe(rotation=180))["orientation"] == "landscape"  # הפוך, אבל עדיין שוכב
    assert metadata_hints(_probe())["orientation"] == "landscape"  # בלי סיבוב: כמו קודם
    assert metadata_hints(_probe(rotate_tag="garbage"))["orientation"] == "landscape"  # ערך משובש: מתעלמים
    assert metadata_hints(_probe(rotation=-90, width=1080, height=1080))["orientation"] == "square"
