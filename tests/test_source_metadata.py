"""בדיקות לרמזים מהמטא-דאטה בשכבת המקור (משימה 2), עם פלט ffprobe לדוגמה.

בלי סרטונים, בלי ffmpeg ובלי אינטרנט: המילונים כאן נראים כמו מה ש-ffprobe מחזיר
עבור סוגי קבצים נפוצים (אייפון, אנדרואיד/וואטסאפ, הורדה מטיקטוק, יוטיוב).
"""
from datetime import date

from checker.check_source import check, metadata_hints, metadata_reason
from checker.judge import GREEN, decide
from checker.types import CheckResult, Media

TODAY = date(2026, 12, 2)
SEARCH_TIP = "Google Lens"


def probe(format_tags=None, video_tags=None, audio_tags=None, width=720, height=1280,
          fps="30/1", bit_rate="1200000"):
    """פלט ffprobe מינימלי, כמו ב-media.metadata."""
    streams = [{"codec_type": "video", "codec_name": "h264", "width": width, "height": height,
                "avg_frame_rate": fps, "duration": "13.4", "tags": video_tags or {}},
               {"codec_type": "audio", "sample_rate": "44100", "tags": audio_tags or {}}]
    return {"streams": streams,
            "format": {"duration": "13.4", "bit_rate": bit_rate, "tags": format_tags or {}}}


# אייפון, ישר מהמצלמה: יצרן, דגם וגרסת iOS
IPHONE = probe(
    format_tags={"major_brand": "qt  ", "com.apple.quicktime.make": "Apple",
                 "com.apple.quicktime.model": "iPhone 14", "com.apple.quicktime.software": "17.1.2"},
    video_tags={"handler_name": "Core Media Video"}, audio_tags={"handler_name": "Core Media Audio"},
    width=1080, height=1920, bit_rate="9000000")

# נשמר מוואטסאפ באנדרואיד: הכלי המובנה של אנדרואיד, קטן, קצב נתונים נמוך, בלי יצרן ודגם
WHATSAPP_ANDROID = probe(
    format_tags={"major_brand": "mp42"},
    video_tags={"handler_name": "VideoHandle"}, audio_tags={"handler_name": "SoundHandle"},
    width=480, height=848, bit_rate="1100000")

# הורד מטיקטוק (yt-dlp): ffmpeg
TIKTOK = probe(
    format_tags={"major_brand": "isom", "encoder": "Lavf60.16.100"},
    video_tags={"handler_name": "VideoHandler"}, audio_tags={"handler_name": "SoundHandler"},
    width=720, height=1280, bit_rate="1500000")

# הורד מיוטיוב
YOUTUBE = probe(
    format_tags={"major_brand": "dash"},
    video_tags={"handler_name": "ISO Media file produced by Google Inc. Created on: 01/12/2021."},
    width=1920, height=1080, bit_rate="4000000")


def media(metadata, post=None):
    return Media(video_path="x.mp4", workdir="/tmp", metadata=metadata, post=post or {})


def meta_reasons(res):
    """ההסברים על הפרטים הטכניים (כולם מסתיימים באזהרה שקל לזייף)."""
    return [r for r in res.reasons if "קל לזייף" in r]


# --- metadata_hints: פונקציה טהורה ---

def test_iphone_original_has_device_and_is_not_reencoded():
    hints = metadata_hints(IPHONE)
    assert hints["device"] == "Apple iPhone 14"
    assert hints["software"] == "17.1.2"
    assert hints["writer"] == "Apple"
    assert hints["reencoded"] is False
    assert hints["messaging_app_like"] is False
    assert hints["resolution"] == "1080x1920" and hints["orientation"] == "portrait"
    assert hints["fps"] == 30.0 and hints["bitrate_kbps"] == 9000
    assert hints["brand"] == "qt"


def test_whatsapp_like_file():
    hints = metadata_hints(WHATSAPP_ANDROID)
    assert hints["writer"] == "Android"  # "VideoHandle" (אנדרואיד), לא "VideoHandler" (ffmpeg)
    assert hints["device"] is None
    assert hints["reencoded"] is None  # מצלמות אנדרואיד רבות לא כותבות יצרן ודגם, אז לא יודעים
    assert hints["messaging_app_like"] is True


def test_tiktok_download_is_reencoded_by_the_platform():
    hints = metadata_hints(TIKTOK, via_link=True)
    assert hints["writer"] == "ffmpeg"
    assert hints["encoder"] == "Lavf60.16.100"
    assert hints["handlers"] == ["VideoHandler", "SoundHandler"]
    assert hints["reencoded"] is True
    assert hints["messaging_app_like"] is False  # הגיע מקישור, לא מאפליקציית הודעות


def test_youtube_is_written_by_google():
    hints = metadata_hints(YOUTUBE, via_link=True)
    assert hints["writer"] == "Google"
    assert hints["orientation"] == "landscape"
    assert hints["reencoded"] is True


def test_android_camera_with_manufacturer_tags():
    meta = probe(format_tags={"com.android.version": "13", "com.android.manufacturer": "samsung",
                              "com.android.model": "SM-S911B"},
                 video_tags={"handler_name": "VideoHandle"}, width=1080, height=1920, bit_rate="17000000")
    hints = metadata_hints(meta)
    assert hints["device"] == "samsung SM-S911B"
    assert hints["software"] == "Android 13"
    assert hints["writer"] == "Android"
    assert hints["reencoded"] is False


def test_unknown_writer_and_no_numbers():
    meta = {"streams": [{"codec_type": "video"}], "format": {}}
    hints = metadata_hints(meta)
    assert hints["writer"] is None and hints["reencoded"] is None
    assert hints["resolution"] is None and hints["bitrate_kbps"] is None
    assert hints["messaging_app_like"] is False


def test_device_text_from_the_file_is_cleaned():
    meta = probe(format_tags={"com.apple.quicktime.make": "Apple<script>",
                              "com.apple.quicktime.model": "iPhone [15]** " + "x" * 100})
    device = metadata_hints(meta)["device"]
    assert "<" not in device and "[" not in device and "*" not in device
    assert len(device) <= 40


def test_empty_metadata_gives_nothing():
    assert metadata_hints({}) == {}
    assert metadata_hints(None) == {}
    assert metadata_reason({}) is None


# --- check(): ההסבר בעברית, ובלי ציון ---

def test_metadata_never_gives_a_score():
    for meta in (IPHONE, WHATSAPP_ANDROID, TIKTOK, YOUTUBE):
        res = check(media(meta), today=TODAY)
        assert res.fake_score is None  # מטא-דאטה קל לזייף: לא נותנת ציון
        assert res.error is None
        assert "file_meta" in res.details


def test_at_most_one_metadata_reason_and_it_is_last():
    for meta, post in ((IPHONE, None), (WHATSAPP_ANDROID, None), (TIKTOK, {"title": "x"}),
                       (YOUTUBE, {"upload_date": "20200101"})):
        res = check(media(meta, post), today=TODAY)
        found = meta_reasons(res)
        assert len(found) == 1
        assert res.reasons[-1] == found[0]


def test_first_reason_does_not_change():
    """השופט מציג רק את הסיבה הראשונה של כל בדיקה, אז היא צריכה להישאר בדיוק כמו קודם."""
    for post in (None, {"upload_date": "20240807"}, {"title": "#ai"}, {"upload_date": "20261130"}):
        before = check(media({}, post), today=TODAY)
        after = check(media(WHATSAPP_ANDROID, post), today=TODAY)
        assert after.reasons[0] == before.reasons[0]
        assert after.fake_score == before.fake_score


def test_reason_texts():
    iphone = meta_reasons(check(media(IPHONE), today=TODAY))[0]
    assert "iPhone 14" in iphone and "לא הוכחה" in iphone
    whatsapp = meta_reasons(check(media(WHATSAPP_ANDROID), today=TODAY))[0]
    assert "וואטסאפ" in whatsapp
    tiktok = meta_reasons(check(media(TIKTOK, {"title": "dance"}), today=TODAY))[0]
    assert "הרשת החברתית" in tiktok


def test_no_reason_when_nothing_to_say():
    # אנדרואיד בלי יצרן ודגם, גדול ובקצב נתונים גבוה: לא יודעים אם נדחס, אז לא אומרים כלום
    meta = probe(video_tags={"handler_name": "VideoHandle"}, width=1080, height=1920, bit_rate="16000000")
    res = check(media(meta), today=TODAY)
    assert meta_reasons(res) == []
    assert res.details["file_meta"]["reencoded"] is None


def test_broken_metadata_never_raises():
    res = check(media({"streams": "oops", "format": {"tags": {}}}), today=TODAY)
    assert isinstance(res, CheckResult)
    assert res.fake_score is None
    assert "file_meta_error" in res.details
    assert SEARCH_TIP in res.reasons[-1]


def test_judge_verdict_is_the_same_with_and_without_metadata():
    """חוק 3: המטא-דאטה לא משנה את הרמזור, ולא את הסיבות שהמשתמש רואה."""
    def results(source):
        out = {name: CheckResult(name, None, 0.0, ["אין מידע"]) for name in ("signature", "audio", "content")}
        out["image"] = CheckResult("image", 0.05, 0.7, ["ניתוח תמונה"])
        out["source"] = source
        return out

    for meta in (IPHONE, WHATSAPP_ANDROID, TIKTOK, YOUTUBE):
        without = decide(results(check(media({}), today=TODAY)))
        with_meta = decide(results(check(media(meta), today=TODAY)))
        assert with_meta.color == without.color == GREEN
        assert with_meta.reasons == without.reasons
