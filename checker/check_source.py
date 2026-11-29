"""שכבה 2: מקור והקשר.

בגרסה הראשונה הבדיקה הזו חצי ידנית: היא מכינה את תמונות המפתח ומסבירה
למשתמש איך לחפש אותן בחיפוש תמונות הפוך. היא לא נותנת ציון זיוף,
כי סרטון אמיתי שהוצא מהקשרו נראה אמיתי לגמרי.
"""
from .types import CheckResult, Media

LENS_URL = "https://lens.google.com/"
TINEYE_URL = "https://tineye.com/"


def _creation_time(metadata: dict):
    tags = (metadata.get("format") or {}).get("tags") or {}
    for key in ("creation_time", "com.apple.quicktime.creationdate", "date"):
        if tags.get(key):
            return tags[key]
    return None


def check(media: Media) -> CheckResult:
    reasons = [
        "כדי לבדוק אם הסרטון ישן או מוצא מהקשרו, חפשו את תמונות המפתח "
        "ב-Google Lens או ב-TinEye ובדקו מתי הופיעו לראשונה."
    ]
    details = {
        "keyframes": list(media.keyframes),
        "search_tools": {"Google Lens": LENS_URL, "TinEye": TINEYE_URL},
    }

    created = _creation_time(media.metadata or {})
    if created:
        details["creation_time"] = created
        reasons.append(f"לפי נתוני הקובץ הוא נוצר ב-{created} (נתון שקל לשנות, אז רק רמז).")

    return CheckResult("source", None, 0.0, reasons, details=details)
