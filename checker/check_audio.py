"""שכבה 4: זיהוי קול משובט או קול שנוצר ב-AI.

check: הבדיקה הקבועה "audio". עדיין מחזירה None, והשופט לא מתחשב בה (משימה 1 ב-TASKS.md).
make_check(name): בונה בדיקה מגלאי קול מקומי (checker/audio_detectors). הבדיקות האלה ניסיוניות:
run_tests.py מודד אותן, והשופט לא רואה אותן עד שהמספרים יראו שהן לא טועות על קול אמיתי (חוק 3).
"""
import time

from . import audio_detectors
from .types import CheckResult, Media


def check(media: Media) -> CheckResult:
    if not media.audio_path:
        return CheckResult("audio", None, 0.0, ["אין קול בסרטון."])
    return CheckResult("audio", None, 0.0,
                       ["בדיקת קול משובט עוד לא פעילה בגרסה הזו."],
                       error="not implemented yet (TASKS.md, task 1)")


def make_check(name: str):
    """בדיקה שמריצה את גלאי הקול name על הקול של הסרטון (עד 90 שניות, 16kHz מונו)."""

    def check_voice(media: Media) -> CheckResult:
        try:
            detector = audio_detectors.load(name)
            missing = audio_detectors.missing_packages(name)
        except Exception as exc:
            return CheckResult(name, None, 0.0, ["גלאי הקול לא זמין."], error=f"load: {exc}"[:300])
        if missing:
            return CheckResult(name, None, 0.0, ["גלאי הקול לא מותקן כאן."],
                               error="not installed: " + ", ".join(missing))
        if not media.audio_path:
            return CheckResult(name, None, 0.0, ["אין קול בסרטון."])
        start = time.time()
        try:
            from .check_content import _load_wav  # אותה קריאה של קובץ הקול שמשמשת את התמלול

            audio = _load_wav(media.audio_path)
            if audio.size < 16000:  # פחות משנייה של קול
                return CheckResult(name, None, 0.0, ["הקול בסרטון קצר מדי לבדיקה."])
            score = float(detector.score(audio))
        except Exception as exc:
            return CheckResult(name, None, 0.0, ["גלאי הקול לא הצליח לבדוק הפעם."],
                               error=f"{type(exc).__name__}: {exc}"[:300])
        pct = round(score * 100)
        if score >= 0.85:
            reason = f"גלאי קול מעריך סבירות גבוהה ({pct}%) שהדיבור נוצר ב-AI."
        elif score >= 0.5:
            reason = f"גלאי קול מעריך סבירות בינונית ({pct}%) שהדיבור נוצר ב-AI."
        else:
            reason = f"גלאי קול לא מצא סימנים חזקים לקול שנוצר ב-AI ({pct}%)."
        return CheckResult(name, score, 0.5, [reason],
                           details={"seconds": round(time.time() - start, 1), "detector": detector.NAME,
                                    "model": f"{detector.REPO}@{detector.REVISION[:7]}"})

    check_voice.__name__ = f"check_{name}"
    return check_voice
