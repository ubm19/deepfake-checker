"""שכבה 5: ניתוח תוכן.

מתמללים את הדיבור (Whisper) ומחפשים דפוסים שאופייניים להונאות:
כסף, קריפטו, דחיפות, קישור, בקשת פרטים, תרופת פלא.
שימו לב: הציון כאן הוא "חשד להונאה", לא "חשד לזיוף". גם סרטון אמיתי יכול להיות הונאה.
"""
import os

from .types import CheckResult, Media

SCAM_PATTERNS = {
    "כסף והשקעות": ["השקע", "רווח", "תשואה", "מיליון", "מיליארד", "להתעשר",
                    "invest", "profit", "returns", "millionaire"],
    "קריפטו": ["קריפטו", "ביטקוין", "מטבע דיגיטלי", "crypto", "bitcoin"],
    "דחיפות": ["עכשיו", "מהר", "רק היום", "לפני שייגמר", "דחוף", "אחרון",
               "right now", "urgent", "today only", "limited time"],
    "קישור או קבוצה": ["קישור", "לחצו", "תלחצו", "הצטרפו", "קבוצת", "וואטסאפ", "טלגרם",
                       "link", "click", "join", "telegram", "whatsapp"],
    "בקשת פרטים": ["כרטיס אשראי", "מספר כרטיס", "פרטי חשבון", "סיסמה", "קוד אימות",
                   "credit card", "password", "verification code"],
    "תרופת פלא": ["תרופת פלא", "ריפוי מלא", "בלי רופאים", "מרפא", "miracle", "cure"],
}

_model = None


def find_patterns(text: str) -> dict:
    """מחזיר {שם דפוס: [מילים שנמצאו]}. פונקציה טהורה, קלה לבדיקה."""
    lowered = (text or "").lower()
    found = {}
    for name, words in SCAM_PATTERNS.items():
        hits = [w for w in words if w.lower() in lowered]
        if hits:
            found[name] = hits
    return found


def _transcribe(audio_path: str):
    global _model
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    if _model is None:
        size = os.getenv("WHISPER_MODEL", "base")  # small / medium מדויקים יותר אבל איטיים
        _model = WhisperModel(size, device="cpu", compute_type="int8")
    segments, _info = _model.transcribe(audio_path, beam_size=1)
    return " ".join(seg.text for seg in segments).strip()


def check(media: Media) -> CheckResult:
    if not media.audio_path:
        return CheckResult("content", None, 0.0, ["אין דיבור לנתח."])

    try:
        text = _transcribe(media.audio_path)
    except Exception as exc:  # למשל: אין אינטרנט להורדת מודל התמלול בפעם הראשונה
        return CheckResult("content", None, 0.0,
                           ["לא הצלחנו לתמלל את הדיבור הפעם."],
                           error=f"whisper: {str(exc)[:200]}")
    if text is None:
        return CheckResult("content", None, 0.0,
                           ["תמלול הדיבור לא זמין כאן (חסרה הספרייה faster-whisper)."],
                           error="faster-whisper not installed")
    if not text:
        return CheckResult("content", None, 0.0, ["לא זוהה דיבור בסרטון."])

    found = find_patterns(text)
    n = len(found)
    score = {0: 0.1, 1: 0.4, 2: 0.6}.get(n, 0.8)
    if found:
        reason = "בדיבור יש דפוסים שאופייניים להונאה: " + ", ".join(found) + "."
    else:
        reason = "בדיבור לא נמצאו דפוסים אופייניים להונאה."
    return CheckResult("content", score, 0.5, [reason],
                       details={"transcript": text[:1500], "patterns": found})
