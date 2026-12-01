"""שכבה 2ב (ניסיונית): "טביעת האצבע" של קובץ הווידאו. בלי שום מודל, רק חשבון פשוט.

הרעיון: כלים ליצירת סרטונים ב-AI מייצרים קטעים עם מאפיינים קבועים, ואת המאפיינים האלה
אפשר למדוד מהקובץ עצמו (הפלט של ffprobe, שכבר נמצא ב-media.metadata):
1. אורך קבוע: ברוב הכלים בוחרים אורך מתוך כמה אפשרויות (למשל 5, 8 או 10 שניות בדיוק).
   סרטון אמיתי מהטלפון יוצא כמעט תמיד באורך "עקום", כמו 13.47 שניות.
2. 24 פריימים לשנייה (כמו בקולנוע). טלפונים מצלמים בדרך כלל ב-30 או ב-60.
3. שם של כלי AI בתגיות של הקובץ (למשל "Sora" או "Veo" בשדה encoder או comment).

אלה השערות, לא עובדות! לכן הבדיקה ניסיונית: השופט לא רואה אותה, והיא נמדדת ב-run_tests.py
על הסרטונים המסומנים. רק אם המספרים יראו שהיא מבדילה בין אמיתי למזויף בלי אזעקות שווא,
היא תוכל להדליק צהוב (חוק 3 ב-AGENTS.md).

לא נמצא שום רמז = "אין מידע" (None), כי קל מאוד לשנות אורך או קצב פריימים בעריכה.
"""
import re
import time

from .types import CheckResult, Media

# האורכים (בשניות) שכלי AI נפוצים נותנים לבחור. למשל: Veo 4/6/8, Kling ו-Runway 5/10,
# Hailuo 6/10, Sora 10/15 (באפליקציה) ו-4/8/12 (ב-API).
GENERATOR_SECONDS = (4, 5, 6, 8, 10, 12, 15)
# כמה רחוק מהמספר העגול עוד נחשב "בדיוק". העלאה לרשת מוסיפה או מורידה כמה פריימים.
LENGTH_TOLERANCE = 0.1

CINEMA_FPS = (23.9, 24.1)  # 24 פריימים לשנייה (וגם 23.976, הגרסה של הטלוויזיה האמריקאית)

# שמות של כלי AI, כמילה שלמה (\b), כדי ש-"lumafusion" (עורך וידאו רגיל) לא ייחשב "luma".
TOOL_NAMES = {
    "Sora": r"\bsora\b",
    "OpenAI": r"\bopenai\b",
    "Veo": r"\bveo\s?[23]\b|\bgoogle veo\b",  # לא "veo" לבד: בספרדית זו מילה רגילה ("אני רואה")
    "Google DeepMind": r"\bdeepmind\b",
    "Kling": r"\bkling\b",
    "Runway": r"\brunway(ml)?\b",
    "Hailuo": r"\bhailuo\b",
    "Pika": r"\bpika\b",
    "Luma": r"\bluma\b",
    "PixVerse": r"\bpixverse\b",
    "Vidu": r"\bvidu\b",
    "Seedance": r"\bseedance\b",
    "Midjourney": r"\bmidjourney\b",
}

LENGTH_SCORE = 0.6  # רמז חלש אחד
TWO_HINTS_SCORE = 0.75  # שני רמזים חלשים יחד
TOOL_TAG_SCORE = 0.9  # שם של כלי AI בתוך הקובץ: רמז חזק


def _number(value):
    """ממיר טקסט למספר, או None."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_fps(text):
    """'24/1' -> 24.0, '24000/1001' -> 23.976. ערך לא תקין ('0/0', ריק) -> None."""
    if not text:
        return None
    try:
        top, _, bottom = str(text).partition("/")
        fps = float(top) / float(bottom or 1)
    except (ValueError, ZeroDivisionError):
        return None
    return round(fps, 3) if fps > 0 else None


def file_facts(metadata: dict) -> dict:
    """אוסף מהפלט של ffprobe את המספרים שמעניינים אותנו. אף פעם לא זורק שגיאה."""
    metadata = metadata or {}
    fmt = metadata.get("format") or {}
    streams = metadata.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    # אורך: עדיף של ערוץ הווידאו (הקול לפעמים קצת יותר ארוך), ואם אין, של כל הקובץ
    duration = _number(video.get("duration")) or _number(fmt.get("duration"))
    fps = parse_fps(video.get("avg_frame_rate")) or parse_fps(video.get("r_frame_rate"))

    # כל התגיות (של הקובץ ושל כל ערוץ), כדי לחפש בהן שמות של כלים ולשמור אותן למחקר
    tags = {}
    for prefix, source in [("format", fmt)] + [(s.get("codec_type", "stream"), s) for s in streams]:
        for key, value in (source.get("tags") or {}).items():
            tags[f"{prefix}.{key}"] = str(value)[:120]

    return {
        "duration": round(duration, 3) if duration else None,
        "fps": fps,
        "width": video.get("width"),
        "height": video.get("height"),
        "codec": video.get("codec_name"),
        "has_audio": audio is not None,
        "audio_rate": (audio or {}).get("sample_rate"),
        "tags": tags,
    }


def find_hints(facts: dict) -> list:
    """מחזיר רשימת רמזים: ("length", 8), ("fps24", 24.0), ("tool", "Sora")."""
    hints = []
    duration = facts.get("duration")
    if duration:
        nearest = min(GENERATOR_SECONDS, key=lambda s: abs(s - duration))
        if abs(nearest - duration) <= LENGTH_TOLERANCE:
            hints.append(("length", nearest))
    fps = facts.get("fps")
    if fps and CINEMA_FPS[0] <= fps <= CINEMA_FPS[1]:
        hints.append(("fps24", fps))
    text = " ".join(facts.get("tags", {}).values()).lower()
    for name, pattern in TOOL_NAMES.items():
        if re.search(pattern, text):
            hints.append(("tool", name))
    return hints


def _reason(kind, value) -> str:
    """הסבר קצר בעברית לכל רמז."""
    if kind == "length":
        return f"הסרטון באורך {value} שניות בדיוק. הרבה כלי AI מייצרים סרטונים באורך קבוע כזה."
    if kind == "fps24":
        return ("בסרטון יש 24 תמונות בשנייה, כמו ברוב כלי ה-AI. "
                "טלפונים מצלמים בדרך כלל 30 או 60 תמונות בשנייה.")
    return f"בפרטים הטכניים של הקובץ מופיע השם {value}, כלי ליצירת סרטונים ב-AI."


def score_hints(hints: list):
    """ממיר רמזים לציון. אין רמזים = None (אין מידע), לא 0."""
    if not hints:
        return None
    if any(kind == "tool" for kind, _ in hints):
        return TOOL_TAG_SCORE
    return TWO_HINTS_SCORE if len(hints) >= 2 else LENGTH_SCORE


def check(media: Media) -> CheckResult:
    start = time.time()
    try:
        facts = file_facts(media.metadata)
        if not facts["duration"] and not facts["fps"] and not facts["tags"]:
            return CheckResult("fingerprint", None, 0.0, ["לא הצלחנו לקרוא את הפרטים הטכניים של הקובץ."],
                               error="no metadata")
        hints = find_hints(facts)
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return CheckResult("fingerprint", None, 0.0, ["לא הצלחנו לבדוק את הפרטים הטכניים של הקובץ."],
                           error=f"{type(exc).__name__}: {exc}"[:300])

    details = {**facts, "hints": [f"{kind}:{value}" for kind, value in hints],
               "seconds": round(time.time() - start, 3)}
    score = score_hints(hints)
    if score is None:
        return CheckResult("fingerprint", None, 0.0,
                           ["לא מצאנו בקובץ רמזים טכניים לכלי AI. קל לשנות אותם, "
                            "אז זה לא אומר שהסרטון אמיתי."],
                           details=details)
    confidence = 0.6 if score >= TOOL_TAG_SCORE else 0.3
    return CheckResult("fingerprint", score, confidence, [_reason(k, v) for k, v in hints], details=details)
