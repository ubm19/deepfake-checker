"""השופט: משקלל את חמש הבדיקות לרמזור.

העיקרון: אדום רק על ראיה חזקה. סימון של סרטון אמיתי כמזויף פוגע באנשים,
ולכן כשאין ראיות חזקות התשובה היא צהוב עם הסבר.
הספים כאן הם ניחוש ראשון: מכיילים אותם לפי run_tests.py (משימה 4 ב-TASKS.md).
"""
from .types import CheckResult, Verdict

RED = "אדום"
YELLOW = "צהוב"
GREEN = "ירוק"

STRONG = 0.85  # מעל זה: ראיה חזקה
MEDIUM = 0.5  # מעל זה: חשד
SCAM = 0.6  # ציון תוכן שממנו מדליקים צהוב
LOW = 0.2  # מתחת לזה: אין סימנים

ACTIONS = {
    RED: [
        "לא להעביר הלאה.",
        "לא ללחוץ על קישורים, לא למלא פרטים ולא להעביר כסף.",
        "אם נראה שמדובר במישהו שאתם מכירים, להתקשר אליו ישירות ולשאול.",
    ],
    YELLOW: [
        "לא להעביר הלאה לפני שבודקים.",
        "לחפש את הנושא באתר חדשות אמין.",
        "לחפש את תמונות המפתח בחיפוש תמונות הפוך.",
    ],
    GREEN: [
        "עדיין כדאי לבדוק מתי ואיפה צולם, כי גם סרטון אמיתי יכול להיות מוצא מהקשרו.",
    ],
}


def _score(results: dict, name: str):
    res = results.get(name)
    return None if res is None else res.fake_score


def _top_reasons(results: dict, limit: int = 3) -> list:
    """הסיבות של הבדיקות שהכי בטוחות בעצמן, קודם."""
    ranked = []
    for res in results.values():
        if not isinstance(res, CheckResult) or not res.reasons:
            continue
        strength = 0.0 if res.fake_score is None else abs(res.fake_score - 0.5) * 2 * res.confidence
        ranked.append((strength, res.error is None, res.reasons[0]))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    reasons = []
    for _strength, _ok, text in ranked:
        if text not in reasons:
            reasons.append(text)
        if len(reasons) == limit:
            break
    return reasons


def decide(results: dict) -> Verdict:
    sig = _score(results, "signature")
    img = _score(results, "image")
    aud = _score(results, "audio")
    con = _score(results, "content")
    scam = con is not None and con >= SCAM

    if sig is not None and sig >= 0.9:
        color, headline = RED, "כנראה נוצר ב-AI: בקובץ יש חתימה שאומרת זאת."
    elif (img is not None and img >= STRONG) or (aud is not None and aud >= STRONG):
        color, headline = RED, "כנראה מזויף."
    elif (img is not None and img >= MEDIUM) or (aud is not None and aud >= MEDIUM) or scam:
        color, headline = YELLOW, "חשוד. כדאי לבדוק לפני שמאמינים או מעבירים הלאה."
    elif img is not None and img < LOW and (aud is None or aud < MEDIUM) and (con is None or con < 0.4):
        color, headline = GREEN, "לא מצאנו סימנים לזיוף."
    else:
        color, headline = YELLOW, "לא בטוח. לא מצאנו ראיות חזקות לכאן או לכאן."

    if color == RED and scam:
        headline = "כנראה מזויף, ונראה כמו ניסיון הונאה."
    elif color == GREEN and scam:  # לא אמור לקרות לפי הכללים, אבל ליתר ביטחון
        color, headline = YELLOW, "לא מצאנו סימני AI, אבל התוכן נראה כמו הונאה."

    return Verdict(color=color, headline=headline,
                   reasons=_top_reasons(results), actions=list(ACTIONS[color]))
