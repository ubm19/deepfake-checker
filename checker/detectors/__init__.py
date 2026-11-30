"""גלאי AI מקומיים: מודלים פתוחים וחינמיים שרצים אצלנו (בקולאב, בשרת, במחשב).

בלי שירות חיצוני, בלי מפתחות ובלי מכסה. המודל יורד מ-Hugging Face בפעם הראשונה ונשמר.

כל גלאי הוא מודול קטן בתיקייה הזו, עם אותו "ממשק":
    NAME      שם קצר להצגה
    REPO      איפה המודל נמצא ב-Hugging Face
    REVISION  גרסה נעולה (commit), כדי שהמודל לא ישתנה לנו בלי שנדע
    LICENSE   הרישיון של המודל
    REQUIRES  שמות החבילות שהגלאי צריך (pip)
    score(images) -> list[float]
              מקבל רשימת תמונות (PIL) ומחזיר לכל אחת הסתברות בין 0 ל-1 שהיא נוצרה ב-AI.

הוספת גלאי חדש: כותבים מודול כזה ומוסיפים אותו ל-DETECTORS למטה. זהו.
"""
import importlib
import importlib.util

# שם הגלאי -> המודול שלו. הייבוא קורה רק כשצריך, כדי שגלאי שלא מותקן לא ישבור את השאר.
DETECTORS = {
    "detectra": "checker.detectors.detectra",
    "smaug": "checker.detectors.smaug",
}


def load(name: str):
    """מחזיר את המודול של הגלאי. זורק KeyError אם אין גלאי כזה."""
    return importlib.import_module(DETECTORS[name])


def missing_packages(name: str) -> list:
    """אילו חבילות שהגלאי צריך לא מותקנות כאן. רשימה ריקה = אפשר להריץ."""
    return [pkg for pkg in load(name).REQUIRES if importlib.util.find_spec(pkg) is None]


def installed() -> list:
    """שמות הגלאים שכל החבילות שלהם מותקנות."""
    return [name for name in DETECTORS if not missing_packages(name)]
