"""שכבה 1: חתימה דיגיטלית (C2PA).

אם בקובץ יש חתימה שאומרת שהוא נוצר ב-AI, זו כמעט הוכחה.
אם אין חתימה, זה לא אומר כלום: רוב הסרטונים ברשת בלי חתימה.
"""
from .types import CheckResult, Media

# הסימון הרשמי של תוכן שנוצר ב-AI בתקן C2PA / IPTC
AI_MARKERS = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "algorithmicmedia",
)


def _read_manifest(path: str):
    import c2pa  # pip install c2pa-python

    if hasattr(c2pa, "Reader"):
        reader = c2pa.Reader(path)
        try:
            return reader.json()
        finally:
            close = getattr(reader, "close", None)
            if callable(close):
                close()
    return c2pa.read_file(path, None)  # גרסאות ישנות של הספרייה


def check(media: Media) -> CheckResult:
    try:
        import c2pa  # noqa: F401
    except ImportError:
        return CheckResult("signature", None, 0.0,
                           ["בדיקת החתימה לא זמינה כאן (חסרה הספרייה c2pa-python)."],
                           error="c2pa-python not installed")
    except Exception as exc:
        # הספרייה מותקנת, אבל החלק המהודר שלה (libc2pa_c.so) לא נטען, למשל במחשב אחר.
        # אז היא זורקת RuntimeError ולא ImportError. בדיקה אף פעם לא זורקת שגיאה החוצה.
        return CheckResult("signature", None, 0.0,
                           ["בדיקת החתימה לא זמינה כאן (הספרייה c2pa-python לא נטענה)."],
                           error=f"c2pa-python failed to load: {exc}"[:300])

    try:
        manifest = _read_manifest(media.video_path)
    except Exception as exc:  # בלי חתימה הספרייה זורקת שגיאה, וזה המצב הנפוץ
        return CheckResult("signature", None, 0.1,
                           ["אין בקובץ חתימה דיגיטלית. זה נפוץ, ולא אומר שהסרטון מזויף."],
                           details={"reader": str(exc)[:200]})

    text = str(manifest or "").lower()
    if not text.strip():
        return CheckResult("signature", None, 0.1,
                           ["אין בקובץ חתימה דיגיטלית. זה נפוץ, ולא אומר שהסרטון מזויף."])

    if any(marker in text for marker in AI_MARKERS):
        return CheckResult("signature", 0.95, 0.9,
                           ["בקובץ יש חתימה דיגיטלית שמציינת שהוא נוצר או נערך ב-AI."],
                           details={"manifest_excerpt": text[:500]})

    return CheckResult("signature", 0.2, 0.4,
                       ["בקובץ יש חתימה דיגיטלית, ולא מצוין בה שימוש ב-AI."],
                       details={"manifest_excerpt": text[:500]})
