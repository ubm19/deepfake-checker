"""בדיקות למנוע המתמטי, חלק 6: פרטי הקידוד (checker/check_codec.py).

רוב הבדיקות על מילונים מומצאים בצורה של הפלט של ffprobe, בלי ffmpeg (כמו ב-GitHub).
הבדיקה עם ffmpeg יוצרת סרטון קטן בתיקייה זמנית, ומדלגת כשאין ffmpeg.
"""
import math
import shutil
import subprocess

import pytest

import run_tests
from checker import check_codec as cc
from checker.preprocess import cleanup, prepare
from checker.types import CheckResult, Media

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="אין ffmpeg")

NUMBERS = ("color_tagged", "hdr", "full_range", "bframes", "audio_rate_khz", "audio_channels")

# כמו סרטון HDR מאייפון: HEVC של 10 ביט, HLG, תגיות צבע BT.2020, ועוד ערוץ "data" של אפל
IPHONE = {"format": {"format_name": "mov,mp4"}, "streams": [
    {"codec_type": "video", "codec_name": "hevc", "profile": "Main 10", "pix_fmt": "yuv420p10le",
     "color_range": "tv", "color_space": "bt2020nc", "color_primaries": "bt2020", "color_transfer": "arib-std-b67",
     "has_b_frames": 2, "side_data_list": [{"side_data_type": "DOVI configuration record"},
                                           {"side_data_type": "Display Matrix", "rotation": -90}]},
    {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 2},
    {"codec_type": "data", "codec_name": "none"},
]}
# כמו קידוד בהגדרות ברירת המחדל: בלי תגיות צבע, ובלי קול
BARE = {"streams": [{"codec_type": "video", "codec_name": "h264", "profile": "High", "pix_fmt": "yuv420p",
                     "has_b_frames": 0}]}


def test_iphone_like_hdr_stream():
    numbers = cc.codec_numbers(IPHONE)
    assert numbers["color_tagged"] == 1 and numbers["hdr"] == 1 and numbers["full_range"] == 0
    assert numbers["bframes"] == 1 and numbers["audio_rate_khz"] == 44.1 and numbers["audio_channels"] == 2
    assert numbers["colors"] == "bt2020nc/bt2020/arib-std-b67" and numbers["profile"] == "main 10"


def test_bare_stream_without_audio():
    numbers = cc.codec_numbers(BARE)
    assert numbers["color_tagged"] == 0 and numbers["hdr"] == 0 and numbers["bframes"] == 0
    assert numbers["full_range"] is None  # לא כתוב = לא ידוע, לא 0
    assert numbers["audio_rate_khz"] is None and numbers["audio_channels"] is None
    assert numbers["colors"] is None


@pytest.mark.parametrize("extra, tagged, hdr, full", [
    ({"color_space": "unknown", "color_primaries": "reserved", "color_transfer": ""}, 0, 0, None),
    ({"color_transfer": "smpte2084", "color_range": "pc"}, 1, 1, 1),  # PQ (HDR10), טווח מלא
    ({"color_space": "bt709", "side_data_list": [{"side_data_type": "Mastering display metadata"}]}, 1, 1, None),
])
def test_color_tags_hdr_and_range(extra, tagged, hdr, full):
    numbers = cc.codec_numbers({"streams": [{**BARE["streams"][0], **extra}]})
    assert (numbers["color_tagged"], numbers["hdr"], numbers["full_range"]) == (tagged, hdr, full)


def test_garbage_never_raises_and_never_nan():
    garbage = [
        {}, None, "x", {"streams": "x"}, {"streams": [None, 5, "x"]},
        {"streams": [{"codec_type": "video", "color_space": 5, "color_range": None, "has_b_frames": "nan",
                      "side_data_list": 5, "disposition": "x", "profile": ["x"]},
                     {"codec_type": "audio", "sample_rate": "inf", "channels": "-2"}]},
        {"streams": [{"codec_type": "video", "has_b_frames": -1, "side_data_list": [None, "x", {}]},
                     {"codec_type": "audio", "sample_rate": "abc", "channels": None}]},
    ]
    for metadata in garbage:
        numbers = cc.codec_numbers(metadata)
        for name in NUMBERS:
            value = numbers[name]
            assert value is None or (isinstance(value, float) and math.isfinite(value)), (metadata, name)
    assert all(cc.codec_numbers({})[name] is None for name in NUMBERS)


def test_cover_art_is_not_a_video():
    """קובץ קול עם תמונת שער: ffprobe מראה אותה כערוץ וידאו, אבל אין בו תמונה שזזה."""
    song = {"streams": [{"codec_type": "audio", "sample_rate": "48000", "channels": 2},
                        {"codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}}]}
    assert cc.video_stream(song) is None
    assert cc.check(Media(video_path="x.m4a", workdir="/tmp", metadata=song)).error == "no metadata"


def test_check_measures_without_a_score():
    res = cc.check(Media(video_path="x.mp4", workdir="/tmp", metadata=IPHONE))
    assert res.name == "codec" and res.fake_score is None and res.error is None  # רק מודדים (חוק 3)
    assert res.details["hdr"] == 1 and res.details["audio_rate_khz"] == 44.1 and res.reasons


def test_check_errors_never_raise(monkeypatch):
    for metadata in ({}, None, {"streams": "x"}, {"streams": [{"codec_type": "audio"}]}):
        res = cc.check(Media(video_path="x.mp4", workdir="/tmp", metadata=metadata))
        assert res.fake_score is None and res.error == "no metadata"

    def explode(metadata):
        raise RuntimeError("bad metadata")

    monkeypatch.setattr(cc, "codec_numbers", explode)
    res = cc.check(Media(video_path="x.mp4", workdir="/tmp", metadata=BARE))
    assert res.fake_score is None and res.error == "RuntimeError: bad metadata"


def test_codec_is_experimental_and_measured_in_run_tests():
    from checker import pipeline

    assert "codec" in pipeline.EXPERIMENTAL and "codec" not in pipeline.CHECKS  # השופט לא רואה אותה
    res = cc.check(Media(video_path="x.mp4", workdir="/tmp", metadata=BARE))
    cols = run_tests.score_columns({"codec": res})
    assert cols["codec_color_tagged"] == 0 and cols["codec_bframes"] == 0 and cols["codec_full_range"] == ""
    assert "תגיות צבע בקובץ 0.0" in run_tests.scores_line(cols)
    assert "codec" in run_tests.FEATURE_CHECKS and "cadence" in run_tests.FEATURE_CHECKS


def _make_video(path, tags):
    """סרטון בדיקה של 2 שניות. tags=True: עם תגיות צבע BT.709, כמו שמצלמה כותבת."""
    extra = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"] if tags else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25",
                    "-t", "2", "-c:v", "mpeg4", *extra, str(path)], check=True)


@needs_ffmpeg
@pytest.mark.parametrize("tags, expected", [(True, 1), (False, 0)])
def test_real_video_color_tags(tmp_path, tags, expected):
    video = tmp_path / "clip.mp4"
    _make_video(video, tags)
    media = prepare(str(video))
    try:
        res = cc.check(media)
        assert res.error is None and res.details["color_tagged"] == expected
    finally:
        cleanup(media)
