"""המנוע המתמטי, חלק 6 (ניסיוני): פרטי הקידוד של הקובץ. בלי מודל, בלי numpy ובלי קריאה נוספת ל-ffprobe.

כל המידע כבר נמצא ב-media.metadata (הפלט של ffprobe, ש-preprocess אוסף). ההשערה:
- מצלמה של טלפון כותבת הרבה פרטים על הקידוד: תגיות צבע (BT.709, או HDR מסוג HLG באייפון),
  תמונות B (B-frames), קול ב-48kHz, פרופיל מסוים.
- מחולל AI מקודד לעתים קרובות בהגדרות ברירת המחדל, בלי תגיות צבע.

מודדים שישה מספרים (None = לא ידוע):
1. תגיות צבע (color_tagged): 1 אם כתוב בקובץ איזה מרחב צבע הוא משתמש, 0 אם לא.
2. HDR: 1 אם התמונה ב-HDR (HLG או PQ, או מידע HDR נוסף בקובץ), 0 אם לא.
3. טווח מלא (full_range): 1 = טווח מלא (pc), 0 = טווח רגיל (tv), None = לא כתוב.
4. תמונות B (bframes): 1 אם יש תמונות שמפוענחות לפי תמונה שבאה אחריהן, 0 אם לא.
5. קצב הדגימה של הקול, באלפים לשנייה (audio_rate_khz), למשל 44.1 או 48.
6. מספר ערוצי הקול (audio_channels): 1 = מונו, 2 = סטריאו.

לא כפילות: מה שכבר נבדק במקום אחר (התוכנה שכתבה את הקובץ, המכשיר, רזולוציה, קצב פריימים, קצב נתונים,
אורך, שם של כלי AI) נשאר ב-check_source.py וב-check_fingerprint.py.

אזהרה: הרשתות החברתיות מקודדות מחדש כל סרטון שמעלים, ואז הרבה מהפרטים האלה נמחקים או מתחלפים.
לכן זו רק השערה, שצריך למדוד בכל סבב ולקרוא לפי פלטפורמה. הבדיקה רק מודדת (fake_score=None).
"""
import math
import time

from .types import CheckResult, Media

NOT_SET = ("", "unknown", "unspecified", "reserved", "n/a", "none")  # ערכים שאומרים "לא כתוב כלום"
HDR_TRANSFERS = ("arib-std-b67", "smpte2084")  # HLG (אייפון) ו-PQ (HDR10)
HDR_SIDE_DATA = ("mastering display", "content light level", "dovi", "dolby vision", "hdr")


def _dict(x) -> dict:
    """מילון, או מילון ריק אם קיבלנו משהו אחר (המטא-דאטה מגיעה מהקובץ ויכולה להיות כל דבר)."""
    return x if isinstance(x, dict) else {}


def _text(x) -> str:
    """טקסט קטן ונקי, או "" אם זה לא טקסט."""
    return x.strip().lower()[:40] if isinstance(x, str) else ""


def _number(x):
    """מספר רגיל, או None. אף פעם לא NaN או אינסוף."""
    try:
        value = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return round(value, 4) if math.isfinite(value) else None


def _streams(metadata, kind: str) -> list:
    """כל הערוצים מסוג מסוים ("video" או "audio"). תמונת שער (cover) היא לא ערוץ וידאו אמיתי."""
    streams = _dict(metadata).get("streams")
    streams = streams if isinstance(streams, list) else []
    return [s for s in streams if isinstance(s, dict) and s.get("codec_type") == kind
            and not _dict(s.get("disposition")).get("attached_pic")]


def video_stream(metadata):
    """ערוץ הווידאו הראשון, או None אם אין."""
    found = _streams(metadata, "video")
    return found[0] if found else None


def codec_numbers(metadata: dict) -> dict:
    """כל המספרים מהפלט של ffprobe. פונקציה טהורה: מקבלת מילון ומחזירה מילון, ואף פעם לא זורקת."""
    video = _dict(video_stream(metadata))  # מילון ריק = אין ערוץ וידאו
    audio = _dict((_streams(metadata, "audio") or [None])[0])  # מילון ריק = אין קול
    colors = [_text(video.get(k)) for k in ("color_space", "color_primaries", "color_transfer")]
    side_data = video.get("side_data_list")
    side = " ".join(_text(_dict(d).get("side_data_type")) for d in side_data) if isinstance(side_data, list) else ""
    tagged = any(c not in NOT_SET for c in colors)
    hdr = colors[2] in HDR_TRANSFERS or any(word in side for word in HDR_SIDE_DATA)
    color_range = _text(video.get("color_range"))
    b_frames = _number(video.get("has_b_frames"))  # כמה תמונות המפענח צריך לחכות (0 = אין תמונות B)
    rate = _number(audio.get("sample_rate"))
    channels = _number(audio.get("channels"))
    return {
        "color_tagged": float(tagged) if video else None,  # True -> 1.0, False -> 0.0
        "hdr": float(hdr) if video else None,
        "full_range": 1.0 if color_range in ("pc", "jpeg") else 0.0 if color_range in ("tv", "mpeg") else None,
        "bframes": None if b_frames is None or b_frames < 0 else float(b_frames > 0),
        "audio_rate_khz": round(rate / 1000, 3) if rate and rate > 0 else None,
        "audio_channels": channels if channels and channels > 0 else None,
        # הקשר, לא מספרים להשוואה
        "profile": _text(video.get("profile")) or None,
        "pix_fmt": _text(video.get("pix_fmt")) or None,
        "colors": "/".join(c or "-" for c in colors) if any(colors) else None,
    }


def check(media: Media) -> CheckResult:
    start = time.time()
    try:
        if video_stream(media.metadata) is None:
            # גם קובץ קול בלי תמונה מגיע לכאן
            return CheckResult("codec", None, 0.0, ["אין בקובץ פרטים על הקידוד של התמונה."],
                               error="no metadata")
        numbers = codec_numbers(media.metadata)
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return CheckResult("codec", None, 0.0, ["לא הצלחנו לקרוא את פרטי הקידוד של הקובץ הפעם."],
                           error=f"{type(exc).__name__}: {exc}"[:300])
    details = {**numbers, "seconds": round(time.time() - start, 3)}
    # בשלב הזה רק מודדים: אין ציון עד שנראה בכל סבבי הבדיקה שזה באמת מבדיל (חוק 3)
    return CheckResult("codec", None, 0.0, ["קראנו את פרטי הקידוד של הקובץ (בדיקה ניסיונית, עוד לא משפיעה על התשובה)."],
                       details=details)
