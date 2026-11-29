"""שכבה 3: ניתוח תמונה בעזרת גלאי AI של Sightengine.

המפתחות נקראים ממשתני סביבה, לעולם לא נכתבים בקוד:
  SIGHTENGINE_API_USER, SIGHTENGINE_API_SECRET
במסלול החינמי יש 2,000 פעולות בחודש ועד 500 ביום, ולכן בודקים רק כמה תמונות מפתח.
"""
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
    scores, errors = [], []
    for path in frames:
        try:
            scores.append(_score_frame(path, user, secret))
        except Exception as exc:
            errors.append(str(exc)[:200])

    if not scores:
        return CheckResult("image", None, 0.0, ["גלאי ה-AI לא החזיר תשובה."],
                           error="; ".join(errors) or "no scores")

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
                       details={"frame_scores": scores, "errors": errors})
