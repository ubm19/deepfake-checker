"""תווית ה-AI של טיקטוק: טיקטוק עצמה מסמנת סרטוני AI בנתונים של הפוסט.

הסימון נעשה על ידי מי שפרסם ("Creator labeled as AI-generated") או על ידי המערכות של טיקטוק
("AI-generated"). זה סימן חזק, חינמי, ובלי שום מודל שלנו: אנחנו רק קוראים מה שכבר כתוב בפוסט.

הבעיה: yt-dlp קורא את הנתונים האלה מהדף של טיקטוק, אבל לא מעביר אותם הלאה. לכן "עוטפים" את
הפונקציה של yt-dlp שמפרקת את נתוני הפוסט: היא ממשיכה לעבוד בדיוק כמו קודם, ורק מוסיפה לתוצאה
את השדות של תווית ה-AI (בשם dfc_ai_flags). אם yt-dlp ישתנה והעטיפה תיכשל, ההורדה עובדת כרגיל
ופשוט לא תהיה תווית.

את שמות השדות (aigcLabelType, moderationAigcLabelType, IsAigc ...) לקחנו מתיעוד של כלים אחרים,
לא מטיקטוק עצמה, ולכן מחפשים אותם בכל מקום בנתונים, ולא בנתיב מסוים. 0 או ריק = אין תווית.
"""

# שמות השדות שמסמנים AI (בגרסת האתר ובגרסת האפליקציה של טיקטוק)
AI_KEYS = ("aigcLabelType", "moderationAigcLabelType", "aigc_label_type", "moderation_aigc_label_type",
           "IsAigc", "isAigc", "is_aigc", "created_by_ai", "aigcDescription", "aigc_description")
MAX_DEPTH = 6  # כמה עמוק לחפש בתוך הנתונים (הם מקוננים, אבל לא עמוק מאוד)


def find_ai_flags(data, depth: int = 0) -> dict:
    """מחפש את שדות תווית ה-AI בכל מקום בנתוני הפוסט. מחזיר רק שדות עם ערך (לא 0, לא ריק)."""
    found = {}
    if depth > MAX_DEPTH:
        return found
    if isinstance(data, dict):
        for key, value in data.items():
            if key in AI_KEYS and value not in (None, "", 0, "0", False, "false"):
                found[key] = value
            elif isinstance(value, (dict, list)):
                for k, v in find_ai_flags(value, depth + 1).items():
                    found.setdefault(k, v)
    elif isinstance(data, list):
        for item in data[:50]:
            for k, v in find_ai_flags(item, depth + 1).items():
                found.setdefault(k, v)
    return found


def has_ai_label(flags: dict) -> bool:
    """האם יש תווית AI. תיאור טקסט לבד (aigcDescription) לא נחשב: רק שדה שהוא סימון של ממש."""
    return any(key not in ("aigcDescription", "aigc_description") for key in (flags or {}))


def _wrap(cls, name: str) -> None:
    """עוטף את הפונקציה name במחלקה cls: מחזירה אותה תוצאה, ועוד dfc_ai_flags אם נמצאו."""
    original = getattr(cls, name, None)
    if original is None or getattr(original, "_dfc_wrapped", False):
        return

    def wrapped(self, aweme_detail, *args, **kwargs):
        info = original(self, aweme_detail, *args, **kwargs)
        try:
            flags = find_ai_flags(aweme_detail)
            if flags and isinstance(info, dict):
                info["dfc_ai_flags"] = flags
        except Exception:  # תווית היא תוספת: היא אף פעם לא מפילה הורדה
            pass
        return info

    wrapped._dfc_wrapped = True
    setattr(cls, name, wrapped)


def install() -> bool:
    """מפעיל את העטיפה על yt-dlp (פעם אחת). מחזיר False אם yt-dlp לא מותקן או השתנה."""
    try:
        from yt_dlp.extractor.tiktok import TikTokBaseIE
    except Exception:
        return False
    _wrap(TikTokBaseIE, "_parse_aweme_video_web")  # הנתונים מהדף באתר
    _wrap(TikTokBaseIE, "_parse_aweme_video_app")  # הנתונים מהאפליקציה
    return True
