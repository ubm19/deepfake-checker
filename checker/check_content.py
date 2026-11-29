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


def _get_model():
    """טוען את מודל התמלול פעם אחת. זורק ImportError אם faster-whisper לא מותקן."""
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        size = os.getenv("WHISPER_MODEL", "base")  # small / medium מדויקים יותר אבל איטיים
        _model = WhisperModel(size, device="cpu", compute_type="int8")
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
