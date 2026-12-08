"""קובץ של קול בלבד: הדוח לא ממליץ לחפש "תמונות מפתח" שלא קיימות. בלי אינטרנט ובלי סרטונים בגיט.

הבאג (נמצא בבדיקת הקבצים המוזרים, PR #53): על הקלטה קולית הדוח אמר "חפשו את תמונות המפתח
ב-Google Lens", וגם ב"מה לעשות עכשיו" הופיע "לחפש את תמונות המפתח בחיפוש תמונות הפוך".
אבל בקובץ כזה אין שום תמונה. הבדיקה של ffmpeg בסוף מדלגת כשאין ffmpeg (כמו ב-GitHub).
"""
import shutil
import subprocess

import pytest

from checker import pipeline
from checker.check_source import check, no_picture
from checker.judge import KEYFRAME_ACTION, YELLOW, decide
from checker.report import to_markdown
from checker.types import CheckResult, Media

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")

AUDIO_ONLY = {"streams": [{"codec_type": "audio", "codec_name": "aac"}]}
VIDEO = {"streams": [{"codec_type": "video", "codec_name": "h264"}, {"codec_type": "audio"}]}
COVER_ART = {"streams": [{"codec_type": "audio"},
                         {"codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}}]}


def media(metadata):
    return Media(video_path="x.m4a", workdir="/tmp", metadata=metadata)


def test_no_picture_only_when_ffprobe_saw_no_video():
    assert no_picture(AUDIO_ONLY) is True
    assert no_picture(COVER_ART) is True  # תמונת שער של שיר היא לא סרטון
    assert no_picture(VIDEO) is False
    assert no_picture({}) is False  # לא יודעים כלום: לא משנים כלום
    assert no_picture(None) is False
    assert no_picture({"streams": "oops"}) is False  # פרטים שבורים = לא יודעים
    assert no_picture({"streams": ["oops", {"codec_type": "audio"}]}) is False


def test_source_skips_the_search_tip_on_audio_only():
    res = check(media(AUDIO_ONLY))
    assert res.details["no_picture"] is True
    assert not any("Google Lens" in r for r in res.reasons)


def test_source_keeps_the_search_tip_on_video():
    res = check(media(VIDEO))
    assert "no_picture" not in res.details
    assert "Google Lens" in res.reasons[-1]


def results(source_details=None, **scores):
    out = {name: CheckResult(name, None, 0.0, ["אין מידע"])
           for name in ("signature", "image", "audio", "content")}
    out["source"] = CheckResult("source", None, 0.0, ["אין מידע"], details=source_details or {})
    for name, score in scores.items():
        out[name] = CheckResult(name, score, 0.7, ["סיבה"])
    return out


@pytest.mark.parametrize("scores", [{}, {"brain": 0.9}, {"content": 0.9}])
def test_judge_drops_the_keyframe_action_only_without_pictures(scores):
    # צהוב "אין ראיות", צהוב "חשוד" (המוח), וצהוב עם דפוסי הונאה
    with_pictures = decide(results(**scores))
    without = decide(results({"no_picture": True}, **scores))
    assert with_pictures.color == without.color == YELLOW  # הצבע לא משתנה, רק ההמלצות
    assert KEYFRAME_ACTION in with_pictures.actions
    assert KEYFRAME_ACTION not in without.actions
    assert [a for a in with_pictures.actions if a != KEYFRAME_ACTION] == without.actions


@needs_ffmpeg
def test_audio_only_file_end_to_end(tmp_path, monkeypatch):
    path = tmp_path / "voice.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=3",
                    "-c:a", "aac", str(path)], check=True)
    monkeypatch.delenv("SIGHTENGINE_API_USER", raising=False)
    monkeypatch.delenv("SIGHTENGINE_API_SECRET", raising=False)
    monkeypatch.delenv("EXPERIMENTAL_CHECKS", raising=False)
    # התמלול צריך להוריד מודל (אין אינטרנט בבדיקות)
    monkeypatch.setitem(pipeline.CHECKS, "content", lambda m: CheckResult("content", None, 0.0, ["אין"]))
    verdict, res = pipeline.analyze(str(path))
    assert res["source"].details.get("no_picture") is True
    md = to_markdown(verdict, res)
    assert "תמונות המפתח" not in md and "Google Lens" not in md
