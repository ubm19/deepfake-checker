"""שכבה 5: ניתוח תוכן.

מתמללים את הדיבור (Whisper) ומחפשים דפוסים שאופייניים להונאות:
כסף, קריפטו, דחיפות, קישור, בקשת פרטים, תרופת פלא, הודעה כאילו מהבנק או מהממשלה,
זכייה בפרס, בקשה להעביר כסף, והמלצה אישית על "שיטה" (כמו בסרטוני מפורסמים מזויפים).
שימו לב: הציון כאן הוא "חשד להונאה", לא "חשד לזיוף". גם סרטון אמיתי יכול להיות הונאה.
"""
import os
import re
from functools import lru_cache

from .types import CheckResult, Media

# איך כותבים מילת מפתח:
# * מחפשים מילים שלמות, לא חלק ממילה. "cure" לא יימצא בתוך "secure".
# * מילת מפתח בעברית נמצאת גם עם אותיות שנצמדות לתחילת מילה (ו, ה, ב, ל, מ, ש, כ):
#   "ביטקוין" נמצא גם ב"בביטקוין" וב"ושהביטקוין". רק לפני המילה הראשונה בביטוי.
# * כוכבית בסוף מילה = כל סיומת: "investment*" מוצא גם "investments".
# * ביטוי של כמה מילים נמצא גם אם יש ביניהן כמה רווחים.
# מילים יומיומיות מדי ("עכשיו", "מהר", "קישור", "join") הוחלפו בביטויים
# שאופייניים להונאה ("השקיעו עכשיו", "לחצו על הקישור"), כדי לא להחשיד דיבור רגיל.
SCAM_PATTERNS = {
    "כסף והשקעות": ["השקעה", "השקעות", "להשקיע", "השקיעו", "תשקיעו", "רווחים",
                    "להרוויח", "תרוויחו", "רווח מובטח", "תשואה", "תשואות", "להתעשר",
                    "מיליונר", "מיליונרים", "הכנסה פסיבית", "כסף קל", "בלי סיכון", "ללא סיכון",
                    "invest", "investing", "investment*", "profit*", "millionaire*",
                    "passive income", "get rich", "easy money", "guaranteed return*",
                    "risk free", "risk-free"],
    "קריפטו": ["קריפטו", "ביטקוין", "מטבע דיגיטלי", "מטבעות דיגיטליים",
               "crypto*", "bitcoin*"],
    "דחיפות": ["השקיעו עכשיו", "תשקיעו עכשיו", "הצטרפו עכשיו", "תצטרפו עכשיו",
               "הירשמו עכשיו", "תירשמו עכשיו", "התקשרו עכשיו", "תתקשרו עכשיו",
               "רק עכשיו", "עכשיו או אף פעם", "רק היום", "מהרו", "תמהרו",
               "לפני שייגמר", "לפני שיגמר", "דחוף", "לזמן מוגבל", "הזדמנות אחרונה",
               "מקומות אחרונים", "act now", "act fast", "urgent", "today only",
               "limited time", "last chance"],
    "קישור או קבוצה": ["לחצו על הקישור", "תלחצו על הקישור", "לחצו על הלינק",
                       "תלחצו על הלינק", "לחצו כאן", "תלחצו כאן", "קישור בביו", "לינק בביו",
                       "קישור בתיאור", "לינק בתיאור", "קישור למטה", "לינק למטה",
                       "הצטרפו לקבוצ*", "תצטרפו לקבוצ*", "קבוצת וואטסאפ", "קבוצת ווטסאפ",
                       "קבוצת הוואטסאפ", "קבוצת טלגרם", "קבוצת הטלגרם", "ערוץ טלגרם",
                       "ערוץ הטלגרם", "click the link", "click here", "link in bio",
                       "link in my bio", "link in the description", "join our group",
                       "join the group", "telegram group", "telegram channel", "whatsapp group"],
    "בקשת פרטים": ["כרטיס אשראי", "כרטיס האשראי", "פרטי האשראי", "מספר כרטיס",
                   "מספר הכרטיס", "פרטי חשבון", "פרטי החשבון", "הסיסמה שלך", "הסיסמה שלכם",
                   "הסיסמא שלך", "הסיסמא שלכם", "קוד אימות", "קוד האימות",
                   "מספר תעודת זהות", "credit card", "card number", "password",
                   "verification code"],
    "תרופת פלא": ["תרופת פלא", "תרופות פלא", "ריפוי מלא", "בלי רופאים", "מרפא",
                  "הרופאים לא רוצים שתדעו", "miracle cure", "doctors hate",
                  "doctors don't want you to know"],
    # מתחזים לבנק, לדואר או לרשות ממשלתית: "החשבון נחסם", "צריך לעדכן פרטים"
    "הודעה כאילו מהבנק או מהממשלה": [
        "החשבון של* נחסם", "החשבון של* הוקפא", "חשבונך נחסם", "חשבונך הוקפא",
        "פעילות חשודה בחשבון", "לעדכן את הפרטים", "לעדכן את פרטיך", "לאמת את הפרטים",
        "לאמת את פרטיך", "מגיע לך החזר", "מגיע לכם החזר", "החבילה של* ממתינה",
        "account suspended", "account has been suspended", "account is locked",
        "unusual activity", "suspicious activity", "verify your account", "update your details"],
    "זכייה בפרס או בהגרלה": [
        "זכית", "זכיתם", "הזוכה המאושר", "הזוכה המאושרת", "נבחרת לקבל", "נבחרתם לקבל",
        "לממש את הפרס", "מתנה חינם", "אייפון חינם", "you won", "you have won",
        "you've won", "lucky winner", "claim your prize", "free iphone"],
    # רומן ברשת או "אני תקוע, תעביר לי כסף"
    "בקשה להעביר כסף": [
        "תעביר* לי כסף", "תעביר* לי את הכסף", "תשלח* לי כסף", "תלווה לי כסף",
        "תלווי לי כסף", "להלוות לי כסף", 'תקוע בחו"ל', 'תקועה בחו"ל', "העברה בנקאית",
        "בביט", "בפייבוקס", "כרטיס מתנה", "כרטיסי מתנה", "גיפט קארד",
        "send me money", "send money", "wire me", "wire transfer", "gift card*",
        "western union"],
    # סרטונים מזויפים של מפורסמים: "גיליתי שיטה", "הפלטפורמה הזאת שינתה לי את החיים"
    "המלצה אישית על שיטה או פלטפורמה": [
        "השיטה הזאת", "השיטה הזו", "הפלטפורמה הזאת", "הפלטפורמה הזו", "גיליתי שיטה",
        "אני אישית משתמש", "אני אישית משתמשת", "כולם שואלים אותי איך",
        "i personally use", "this platform", "everyone asks me how"],
}

# מילים שנראות כמו מילת מפתח עם אות בהתחלה, אבל הן מילה אחרת לגמרי.
# למשל "חדרים מרווחים" זה לא "מ" + "רווחים", "מרק היום" זה לא "מ" + "רק היום",
# ו"לדחוף" זה לא "ל" + "דחוף". מוחקים אותן מהטקסט לפני החיפוש.
NOT_SCAM = ["מרווחים", "מרק", "לדחוף", "מרפא בעיסוק"]

HEBREW_PREFIXES = "והבלמשכ"  # אותיות שנצמדות לתחילת מילה בעברית
MAX_PREFIXES = 3  # למשל "וכש" ב"וכשהשקעתי"

_model = None


def _is_hebrew(char: str) -> bool:
    return "א" <= char <= "ת"


@lru_cache(maxsize=None)
def _keyword_regex(keyword: str):
    """הופך מילת מפתח (כמו "לחצו על הקישור" או "investment*") לביטוי רגולרי.

    נשמר בזיכרון (lru_cache), כדי לא לבנות אותו מחדש בכל סרטון.
    """
    parts = []
    for word in keyword.lower().split():
        if word.endswith("*"):
            parts.append(re.escape(word[:-1]) + r"\w*")  # כל סיומת
        else:
            parts.append(re.escape(word))
    body = r"\s+".join(parts)  # בין המילים: רווח אחד או יותר
    prefix = f"[{HEBREW_PREFIXES}]{{0,{MAX_PREFIXES}}}" if _is_hebrew(keyword[0]) else ""
    # (?<![\w']) ו-(?![\w']): לא באמצע מילה. הגרש נספר כחלק ממילה, כדי ש-"you won"
    # לא יימצא בתוך "you won't".
    return re.compile(rf"(?<![\w']){prefix}{body}(?![\w'])")


# גרשיים בכל הצורות הופכים לסימן אחד: ’ (גרש מעוגל) ו-׳ (גרש עברי) -> ' , ״ -> "
_QUOTES = str.maketrans({"\u2019": "'", "\u05f3": "'", "\u05f4": '"'})


def _normalize(text: str) -> str:
    """אותיות קטנות באנגלית וגרשיים אחידים, כדי שכל צורות הכתיבה ייתפסו."""
    return (text or "").lower().translate(_QUOTES)


def find_patterns(text: str) -> dict:
    """מחזיר {שם דפוס: [מילות המפתח שנמצאו]}. פונקציה טהורה, קלה לבדיקה."""
    text = _normalize(text)
    for innocent in NOT_SCAM:
        text = _keyword_regex(innocent).sub(" ", text)
    found = {}
    for name, keywords in SCAM_PATTERNS.items():
        hits = [k for k in keywords if _keyword_regex(k).search(text)]
        if hits:
            found[name] = hits
    return found


def _get_model():
    """טוען את מודל התמלול פעם אחת. זורק ImportError אם faster-whisper לא מותקן."""
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        size = os.getenv("WHISPER_MODEL", "base")  # small / medium מדויקים יותר אבל איטיים
        _model = WhisperModel(size, device="cpu", compute_type="int8",
                              cpu_threads=max(1, (os.cpu_count() or 2) // 2))  # BENCH ONLY
    return _model


def _load_wav(path: str):
    """קורא את קובץ הקול (wav, 16 ביט, מונו, 16kHz, כמו ש-ffmpeg מכין) למערך numpy.

    ככה faster-whisper לא צריך לפענח את הקובץ בעצמו. הפענוח שלו נשבר עם גרסאות
    חדשות של הספרייה av (השגיאה 'metadata_errors').
    """
    import wave

    import numpy as np

    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM wav")
        frames = wav.readframes(wav.getnframes())
        channels = wav.getnchannels()
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


def _transcribe(audio_path: str):
    try:
        model = _get_model()
    except ImportError:
        return None
    audio = _load_wav(audio_path)
    if audio.size == 0:
        return ""
    segments, _info = model.transcribe(audio, beam_size=1)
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
