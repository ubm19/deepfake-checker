"""שכבה 4: זיהוי קול משובט.

עדיין לא פעיל בגרסה הזו: ראו משימה 1 ב-TASKS.md.
עד אז הבדיקה מחזירה None, והשופט פשוט לא מתחשב בה.
"""
from .types import CheckResult, Media


def check(media: Media) -> CheckResult:
    if not media.audio_path:
        return CheckResult("audio", None, 0.0, ["אין קול בסרטון."])
    return CheckResult("audio", None, 0.0,
                       ["בדיקת קול משובט עוד לא פעילה בגרסה הזו."],
                       error="not implemented yet (TASKS.md, task 1)")
