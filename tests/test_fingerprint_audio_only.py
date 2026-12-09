"""טביעת האצבע על קובץ של קול בלבד: האורך הוא לא רמז. בלי אינטרנט ובלי סרטונים בגיט.

הבאג: הקלטה קולית (m4a, mp3) באורך 10 או 12 שניות בדיוק קיבלה צהוב "חשוד: בפרטים הטכניים
של הקובץ יש סימן שמתאים לכלי AI", עם ההסבר "הסרטון באורך 12 שניות בדיוק". אבל האורך הוא רמז
של כלים ליצירת סרטונים, והוא נמדד רק על סרטונים. בקובץ בלי תמונה הוא לא אומר כלום.
הבדיקה עם ffmpeg בסוף מדלגת כשאין ffmpeg (כמו ב-GitHub).
"""
import shutil
import subprocess

import pytest

from checker import check_fingerprint as fp
from checker import pipeline
from checker.judge import RED, YELLOW, decide
from checker.types import CheckResult, Media

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")


def probe(streams, duration="10.000000", tags=None):
    """פלט ffprobe מינימלי, כמו ב-media.metadata."""
    return {"streams": streams, "format": {"duration": duration, "tags": tags or {}}}


AUDIO = {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "duration": "10.000000"}
VIDEO = {"codec_type": "video", "codec_name": "h264", "width": 720, "height": 1280,
         "avg_frame_rate": "30/1", "duration": "10.000000"}
# תמונת שער של שיר: ffprobe מציג אותה כערוץ "video", עם attached_pic=1 ו-90000 "פריימים בשנייה"
COVER = {"codec_type": "video", "codec_name": "mjpeg", "width": 320, "height": 320,
         "avg_frame_rate": "0/0", "r_frame_rate": "90000/1", "disposition": {"attached_pic": 1}}

VOICE_10S = probe([AUDIO])  # הקלטה קולית של 10 שניות בדיוק
SONG_12S = probe([AUDIO, COVER], duration="12.000000")  # m4a עם תמונת שער
VIDEO_10S = probe([VIDEO, AUDIO])


def media(metadata):
    return Media(video_path="x.m4a", workdir="/tmp", metadata=metadata)


def test_file_facts_knows_if_there_is_a_picture():
    assert fp.file_facts(VIDEO_10S)["has_picture"] is True
    assert fp.file_facts(VOICE_10S)["has_picture"] is False
    assert fp.file_facts(SONG_12S)["has_picture"] is False  # תמונת שער היא לא סרטון
    assert fp.file_facts({})["has_picture"] is None  # לא יודעים
    assert fp.file_facts(None)["has_picture"] is None


def test_no_length_hint_without_a_picture():
    assert fp.find_hints(fp.file_facts(VOICE_10S)) == []
    assert fp.find_hints(fp.file_facts(SONG_12S)) == []
    assert fp.find_hints({"duration": 10.0, "fps": 24.0, "has_picture": False}) == []


def test_video_and_unknown_files_are_unchanged():
    assert fp.find_hints(fp.file_facts(VIDEO_10S)) == [("length", 10)]
    # בלי has_picture (למשל מילון ישן, או ffprobe שלא החזיר ערוצים): בדיוק כמו קודם
    assert fp.find_hints({"duration": 10.0}) == [("length", 10)]
    assert fp.find_hints({"duration": 10.0, "has_picture": None}) == [("length", 10)]


def test_ai_tool_name_still_counts_without_a_picture():
    facts = fp.file_facts(probe([AUDIO], tags={"comment": "Created with Sora"}))
    assert fp.find_hints(facts) == [("tool", "Sora")]


def test_check_on_a_voice_recording():
    for metadata in (VOICE_10S, SONG_12S):
        res = fp.check(media(metadata))
        assert res.fake_score is None and res.error is None  # אין מידע, לא תקלה
        assert res.details["hints"] == [] and res.details["has_picture"] is False
        assert "רק קול" in res.reasons[0]
        assert "הסרטון באורך" not in res.reasons[0]


def results(fingerprint, source_details=None):
    out = {name: CheckResult(name, None, 0.0, ["אין מידע"]) for name in ("signature", "image", "audio", "content")}
    out["source"] = CheckResult("source", None, 0.0, ["אין מידע"], details=source_details or {})
    out["fingerprint"] = fingerprint
    return out


def test_judge_says_not_sure_instead_of_suspicious():
    voice = decide(results(fp.check(media(VOICE_10S))))
    video = decide(results(fp.check(media(VIDEO_10S))))
    assert voice.color == video.color == YELLOW  # הצבע לא משתנה
    assert voice.headline.startswith("לא בטוח")
    assert video.headline.startswith("חשוד")  # בסרטון: כמו קודם
    assert not any("שניות בדיוק" in r for r in voice.reasons)


def test_tiktok_label_and_length_cannot_make_audio_red():
    # הכלל "תווית של טיקטוק + אורך של כלי AI = אדום" נמדד רק על סרטונים
    label = {"platform_ai_flags": {"aigcLabelType": "2"}}
    assert decide(results(fp.check(media(VOICE_10S)), label)).color != RED
    assert decide(results(fp.check(media(VIDEO_10S)), label)).color == RED  # בסרטון: כמו קודם


@needs_ffmpeg
def test_voice_file_end_to_end(tmp_path, monkeypatch):
    path = tmp_path / "voice.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=10",
                    "-c:a", "aac", str(path)], check=True)
    monkeypatch.delenv("SIGHTENGINE_API_USER", raising=False)
    monkeypatch.delenv("SIGHTENGINE_API_SECRET", raising=False)
    monkeypatch.delenv("EXPERIMENTAL_CHECKS", raising=False)
    # התמלול צריך להוריד מודל (אין אינטרנט בבדיקות)
    monkeypatch.setitem(pipeline.CHECKS, "content", lambda m: CheckResult("content", None, 0.0, ["אין"]))
    verdict, res = pipeline.analyze(str(path))
    assert abs(res["fingerprint"].details["duration"] - 10) <= fp.LENGTH_TOLERANCE  # באמת 10 שניות
    assert res["fingerprint"].details["hints"] == []
    assert verdict.color == YELLOW and not verdict.headline.startswith("חשוד")
