"""שכבה 3ב: גלאי AI מקומי על תמונות המפתח (בלי שירות חיצוני ובלי מכסה).

make_check("detectra") מחזיר פונקציית בדיקה רגילה, עם אותו חוזה כמו כל הבדיקות:
מקבלת Media, מחזירה CheckResult, ולעולם לא זורקת שגיאה החוצה.
הגלאים עצמם נמצאים ב-checker/detectors/.

גלאי חדש מתחיל כבדיקה "ניסיונית" (pipeline.EXPERIMENTAL): run_tests.py מודד אותו, והשופט לא רואה אותו.
רק אחרי מדידה הוא עובר לבדיקות הקבועות, עם תפקיד שמתאים למספרים (חוק 3 ב-AGENTS.md).
כרגע: Smaug קבוע (יכול להדליק רק צהוב), Detectra ניסיוני.
"""
import time

from . import detectors
from .types import CheckResult, Media


def _combine(scores: list) -> float:
    """ציון אחד לסרטון: ממוצע שתי התמונות החשודות ביותר (כמו בבדיקת התמונה של Sightengine).

    מספיק שחלק מהסרטון מזויף, אז לא לוקחים ממוצע של הכול. אבל גם לא תמונה אחת בלבד,
    כדי שתמונה מוזרה אחת בסרטון אמיתי לא תכריע לבד.
    """
    top = sorted(scores, reverse=True)[:2]
    return sum(top) / len(top)


def make_check(name: str):
    """בונה בדיקה שמריצה את הגלאי name על כל תמונות המפתח של הסרטון."""

    def check(media: Media) -> CheckResult:
        try:
            detector = detectors.load(name)
            missing = detectors.missing_packages(name)
        except Exception as exc:  # שם גלאי לא מוכר, או קובץ גלאי שבור
            return CheckResult(name, None, 0.0, ["הגלאי המקומי לא זמין."], error=f"load: {exc}"[:300])
        if missing:
            return CheckResult(name, None, 0.0, [f"הגלאי {detector.NAME} לא מותקן כאן."],
                               error="not installed: " + ", ".join(missing))
        if not media.keyframes:
            return CheckResult(name, None, 0.0, ["לא הצלחנו לחלץ תמונות מהסרטון."],
                               error="no keyframes")

        start = time.time()
        try:
            from PIL import Image

            images = []
            for path in media.keyframes:
                with Image.open(path) as img:
                    images.append(img.convert("RGB"))
            scores = [float(s) for s in detector.score(images)]
        except Exception as exc:  # למשל: אין אינטרנט להורדת המודל בפעם הראשונה
            return CheckResult(name, None, 0.0, [f"הגלאי {detector.NAME} לא הצליח לבדוק הפעם."],
                               error=f"{type(exc).__name__}: {exc}"[:300])
        if not scores:
            return CheckResult(name, None, 0.0, [f"הגלאי {detector.NAME} לא החזיר תשובה."],
                               error="no scores")

        score = _combine(scores)
        pct = round(score * 100)
        # המשתמש לא מכיר את שמות המודלים, אז בסיבה כתוב רק "גלאי AI נוסף". השם נשמר ב-details.
        if score >= 0.85:
            reason = f"גלאי AI נוסף, שרץ אצלנו, מעריך סבירות גבוהה ({pct}%) שהתמונות נוצרו ב-AI."
        elif score >= 0.5:
            reason = f"גלאי AI נוסף, שרץ אצלנו, מעריך סבירות בינונית ({pct}%) שהתמונות נוצרו ב-AI."
        else:
            reason = f"גלאי AI נוסף, שרץ אצלנו, לא מצא סימנים חזקים ל-AI ({pct}%)."
        return CheckResult(name, score, 0.5, [reason],
                           details={"frame_scores": scores, "seconds": round(time.time() - start, 1),
                                    "detector": detector.NAME,
                                    "model": f"{detector.REPO}@{detector.REVISION[:7]}"})

    check.__name__ = f"check_{name}"
    return check
