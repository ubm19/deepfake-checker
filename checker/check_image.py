"""שכבה 3: ניתוח תמונה בעזרת גלאי AI של Sightengine.

המפתחות נקראים ממשתני סביבה, לעולם לא נכתבים בקוד:
  SIGHTENGINE_API_USER, SIGHTENGINE_API_SECRET
במסלול החינמי יש 2,000 פעולות בחודש ועד 500 ביום, ולכן בודקים רק כמה תמונות מפתח.

זיכרון (אופציונלי): אם משתנה הסביבה SIGHTENGINE_CACHE מכיל נתיב לקובץ, הציון של כל תמונה
נשמר שם לפי "טביעת אצבע" (hash) של התמונה. כשבודקים שוב את אותו סרטון, לא שולחים שוב
ל-Sightengine ולא מבזבזים את המכסה. נשמרים רק מספרים, לא תמונות. run_tests.py מדליק את זה;
האפליקציה עצמה לא, כדי שלא יישאר שום דבר מהסרטונים של המשתמשים.
"""
import hashlib
import json
import os

from .types import CheckResult, Media

API_URL = "https://api.sightengine.com/1.0/check.json"
MAX_FRAMES = int(os.getenv("IMAGE_MAX_FRAMES", "4"))


def _score_frame(path: str, user: str, secret: str) -> float:
    import requests

    with open(path, "rb") as fh:
        resp = requests.post(
            API_URL,
            files={"media": fh},
            data={"models": "genai", "api_user": user, "api_secret": secret},
            timeout=30,
        )
    data = resp.json()
    if data.get("status") != "success":
        raise RuntimeError((data.get("error") or {}).get("message", "Sightengine error"))
    return float(data["type"]["ai_generated"])


def _frame_key(path: str) -> str:
    """טביעת אצבע של התמונה: אותה תמונה תמיד נותנת אותו מפתח."""
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _load_cache(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}  # אין עדיין קובץ, או שהוא פגום: מתחילים מחדש


def _save_cache(path: str, cache: dict) -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(cache, fh)
        os.replace(tmp, path)  # כותבים לקובץ זמני ואז מחליפים, כדי לא להשאיר קובץ חצי כתוב
    except OSError:
        pass  # זיכרון זה רק חיסכון. אם לא הצלחנו לשמור, הבדיקה עצמה עדיין תקינה


def check(media: Media) -> CheckResult:
    user = os.getenv("SIGHTENGINE_API_USER")
    secret = os.getenv("SIGHTENGINE_API_SECRET")
    if not user or not secret:
        return CheckResult("image", None, 0.0,
                           ["גלאי ה-AI לא מוגדר עדיין (חסרים מפתחות של Sightengine)."],
                           error="missing SIGHTENGINE keys")
    if not media.keyframes:
        return CheckResult("image", None, 0.0, ["לא הצלחנו לחלץ תמונות מהסרטון."],
                           error="no keyframes")

    frames = media.keyframes[:MAX_FRAMES]
    cache_path = os.path.expanduser(os.getenv("SIGHTENGINE_CACHE") or "")  # "~" = תיקיית הבית
    cache = _load_cache(cache_path) if cache_path else {}
    scores, errors, from_cache = [], [], 0
    for path in frames:
        try:
            key = _frame_key(path)
            if key in cache:
                scores.append(cache[key])
                from_cache += 1
                continue
            score = _score_frame(path, user, secret)
            scores.append(score)
            cache[key] = score  # שומרים רק תשובות תקינות, לא שגיאות
        except Exception as exc:
            errors.append(str(exc)[:200])
    if cache_path and len(scores) > from_cache:
        _save_cache(cache_path, cache)

    if not scores:
        return CheckResult("image", None, 0.0, ["גלאי ה-AI לא החזיר תשובה."],
                           error="; ".join(dict.fromkeys(errors)) or "no scores")  # בלי כפילויות

    top = sorted(scores, reverse=True)[:2]
    score = sum(top) / len(top)  # ממוצע שתי התמונות החשודות ביותר
    pct = round(score * 100)
    if score >= 0.85:
        reason = f"גלאי ה-AI מעריך סבירות גבוהה ({pct}%) שהתמונות נוצרו ב-AI."
    elif score >= 0.5:
        reason = f"גלאי ה-AI מעריך סבירות בינונית ({pct}%) שהתמונות נוצרו ב-AI."
    else:
        reason = f"גלאי ה-AI לא מצא סימנים חזקים ל-AI ({pct}%)."

    return CheckResult("image", score, 0.7, [reason],
                       details={"frame_scores": scores, "errors": errors, "from_cache": from_cache})
