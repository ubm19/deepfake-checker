"""מריץ את כל הבדיקות במקביל, מעביר לשופט, ומוחק את הקבצים הזמניים."""
import os
from concurrent.futures import ThreadPoolExecutor

from . import (check_audio, check_content, check_image, check_local, check_signature, check_source,
               check_watermark)
from .judge import decide
from .preprocess import cleanup, prepare
from .types import CheckResult

CHECKS = {
    "signature": check_signature.check,
    "source": check_source.check,
    "image": check_image.check,
    "audio": check_audio.check,
    "content": check_content.check,
    # גלאי AI מקומי (בלי שירות חיצוני). אצל השופט הוא יכול רק להדליק צהוב, לא אדום (judge.LOCAL)
    "smaug": check_local.make_check("smaug"),
    # סימן מים גלוי של כלי AI. לבד: צהוב. יחד עם עוד גלאי שחושד: אדום (judge.WATERMARK)
    "watermark": check_watermark.check,
}

# בדיקות ניסיוניות: גלאים חדשים שעוד לא כוילו. הן רצות רק כשמבקשים אותן במשתנה הסביבה
# EXPERIMENTAL_CHECKS (למשל "detectra,smaug"; run_tests.py עושה את זה לבד).
# התוצאות שלהן חוזרות ב-results ונמדדות, אבל השופט לא רואה אותן (חוק 3 ב-AGENTS.md).
EXPERIMENTAL = {
    "detectra": check_local.make_check("detectra"),
    "tropa": check_audio.make_check("tropa"),  # גלאי קול AI
    "voiceguard": check_audio.make_check("voiceguard"),  # גלאי קול AI, קל ומהיר
}


def active_checks() -> dict:
    """הבדיקות שירוצו עכשיו: חמש הקבועות, ועוד הניסיוניות שביקשו."""
    wanted = [n.strip() for n in os.getenv("EXPERIMENTAL_CHECKS", "").split(",") if n.strip()]
    return {**CHECKS, **{n: EXPERIMENTAL[n] for n in wanted if n in EXPERIMENTAL}}


def _safe(name, fn, media) -> CheckResult:
    """בדיקה שנכשלה לא מפילה את כל הדוח."""
    try:
        return fn(media)
    except Exception as exc:
        return CheckResult(name, None, 0.0, ["הבדיקה נכשלה הפעם."], error=str(exc)[:300])


def analyze(video_path: str, post: dict = None):
    """מחזיר (verdict, results). results = {שם בדיקה: CheckResult}.

    post: מידע על הפוסט כשהסרטון הגיע מקישור (ראו fetch.summarize_info).
    """
    media = prepare(video_path)
    media.post = post or {}
    try:
        checks = active_checks()
        with ThreadPoolExecutor(max_workers=len(checks)) as pool:
            futures = {name: pool.submit(_safe, name, fn, media) for name, fn in checks.items()}
            results = {name: fut.result() for name, fut in futures.items()}
        # השופט מקבל רק את הבדיקות הקבועות. הניסיוניות חוזרות ב-results בשביל המדידה.
        return decide({n: r for n, r in results.items() if n in CHECKS}), results
    finally:
        cleanup(media)


def analyze_url(url: str):
    """מוריד סרטון מקישור, בודק אותו ומוחק אותו. זורק FetchError עם הודעה בעברית אם ההורדה נכשלה."""
    from .fetch import download, remove

    video_path, workdir, post = download(url)
    try:
        return analyze(video_path, post=post)
    finally:
        remove(workdir)
