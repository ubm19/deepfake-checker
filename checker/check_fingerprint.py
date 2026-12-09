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

# 24 פריימים לשנייה בדיוק, כמו שמחוללי AI מוציאים. בלי 23.976: זה הקצב של שידורי טלוויזיה וסרטים
# (24000/1001), ושם הוא מופיע גם בסרטונים אמיתיים. בסבבים 1 עד 7: 24.000 בדיוק ב-20 זיופים ו-0 אמיתיים;
# 23.976 בזיוף 1 ובאמיתי 1 (קטע מ-MiddleEastEye, שבגללו גם המוח נתן לו 82%).
CINEMA_FPS = (23.99, 24.1)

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

# יחס צד של "רשת" של מחולל AI (נמדד בלבד, עוד לא רמז שמשפיע על הציון):
# מחוללי וידאו עובדים על רשת של ריבועים (למשל 64x64 פיקסלים), ולכן לפעמים יוצא להם 704x1280
# במקום 720x1280 של טלפון. 1280/704 = 20:11, בערך 1.818, ולא 16:9 (1.778) כמו במצלמות.
# הרשתות שומרות על היחס גם כשהן מקטינות (למשל 320x582), אז מודדים יחס ולא גודל.
# בסבבים 1 עד 7: 17 מתוך 99 זיופים, ו-2 מתוך 120 אמיתיים (שניהם 352x640 מ-X).
# בחרנו את זה אחרי שראינו את הנתונים, אז רק סבבים חדשים יגידו אם זה מחזיק.
GRID_ASPECT = 20 / 11
GRID_TOLERANCE = 0.006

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


def aspect_ratio(width, height):
    """הצלע הארוכה חלקי הקצרה (תמיד 1 או יותר), או None אם חסר מידע."""
    width, height = _number(width), _number(height)
    if not width or not height:
        return None
    return max(width, height) / min(width, height)


def is_generator_grid(width, height) -> bool:
    """האם יחס הצד קרוב ל-20:11 (כמו 704x1280), ולא ל-16:9 של מצלמות."""
    ratio = aspect_ratio(width, height)
    return ratio is not None and abs(ratio - GRID_ASPECT) <= GRID_TOLERANCE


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

    # האם יש בקובץ תמונה של סרטון (כמו no_picture ב-check_source.py, בכיוון ההפוך).
    # תמונת שער של שיר (attached_pic, למשל ב-mp3 או ב-m4a) לא נחשבת: היא תמונה אחת, לא סרטון.
    # None = לא יודעים (ffprobe לא החזיר ערוצים), ואז find_hints מתנהג כמו קודם.
    pictures = [s for s in streams if s.get("codec_type") == "video"
                and not (s.get("disposition") or {}).get("attached_pic")]

    return {
        "duration": round(duration, 3) if duration else None,
        "fps": fps,
        "width": video.get("width"),
        "height": video.get("height"),
        "codec": video.get("codec_name"),
        "aspect": round(aspect_ratio(video.get("width"), video.get("height")) or 0, 4) or None,
        # 1 = יחס צד של מחולל (20:11). נמדד בלבד, לא נכנס ל-find_hints ולא משנה את הציון
        "grid_aspect": 1.0 if is_generator_grid(video.get("width"), video.get("height")) else 0.0,
        "has_audio": audio is not None,
        "audio_rate": (audio or {}).get("sample_rate"),
        "has_picture": bool(pictures) if streams else None,
        "tags": tags,
    }


def find_hints(facts: dict) -> list:
    """מחזיר רשימת רמזים: ("length", 8), ("fps24", 24.0), ("tool", "Sora").

    האורך וקצב התמונות הם רמזים של כלים ליצירת **סרטונים**, ונמדדו רק על סרטונים.
    בקובץ של קול בלבד (הקלטה קולית, m4a, mp3 עם תמונת שער) הם לא אומרים כלום:
    קובץ קול של 10 שניות בדיוק קיבל "חשוד" ו"הסרטון באורך 10 שניות בדיוק" (משימה 40).
    לכן בלי תמונה בודקים רק שמות של כלי AI בתגיות. רק מוריד רמזים, אף פעם לא מוסיף (חוק 3).
    """
    hints = []
    picture = facts.get("has_picture") is not False  # None (לא יודעים) = כמו קודם
    duration = facts.get("duration")
    if duration and picture:
        nearest = min(GENERATOR_SECONDS, key=lambda s: abs(s - duration))
        if abs(nearest - duration) <= LENGTH_TOLERANCE:
            hints.append(("length", nearest))
    fps = facts.get("fps")
    if fps and picture and CINEMA_FPS[0] <= fps <= CINEMA_FPS[1]:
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
    if score is None and facts.get("has_picture") is False:  # קול בלבד (ראו find_hints)
        return CheckResult("fingerprint", None, 0.0,
                           ["בקובץ יש רק קול, בלי תמונה, אז את האורך שלו לא בודקים. "
                            "שם של כלי AI לא מצאנו בו."],
                           details=details)
    if score is None:
        return CheckResult("fingerprint", None, 0.0,
                           ["לא מצאנו בקובץ רמזים טכניים לכלי AI. קל לשנות אותם, "
                            "אז זה לא אומר שהסרטון אמיתי."],
                           details=details)
    confidence = 0.6 if score >= TOOL_TAG_SCORE else 0.3
    return CheckResult("fingerprint", score, confidence, [_reason(k, v) for k, v in hints], details=details)
