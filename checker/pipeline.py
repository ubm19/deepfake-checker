"""מריץ את כל הבדיקות במקביל (את הכבדות אחת אחת), מעביר לשופט, ומוחק את הקבצים הזמניים."""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import (brain, check_audio, check_color, check_content, check_fingerprint, check_image, check_local,
               check_motion, check_noise, check_signature, check_source, check_voice, check_watermark)
from . import check_cadence  # המנוע המתמטי, חלק 5: קצב הפריימים (ניסיוני)
from . import check_codec  # המנוע המתמטי, חלק 6: פרטי הקידוד של הקובץ (ניסיוני)
from .gallery import copy_keyframes
from .judge import decide
from .preprocess import NOT_A_VIDEO, NotAVideoError, cleanup, nothing_to_check, prepare
from .types import CheckResult
from . import check_avsync  # המנוע המתמטי: האם הקול זז יחד עם התמונה

CHECKS = {
    "signature": check_signature.check,
    "source": check_source.check,
    "image": check_image.check,
    "audio": check_audio.check,
    "content": check_content.check,
    # המנוע המתמטי (בלי מודל, רק numpy). אין להם ציון משלהם; המוח (AFTER) משקלל את המספרים שלהם
    "motion": check_motion.check,  # איך התמונה זזה
    "color": check_color.check,  # צבע, אור ו"רתיחה"
    "voice": check_voice.check,  # הקול (רעש רקע, שקט דיגיטלי, הפסקות)
    # סימן מים גלוי של כלי AI. לבד: צהוב. יחד עם עוד גלאי שחושד: אדום (judge.WATERMARK)
    "watermark": check_watermark.check,
    # טביעת האצבע של הקובץ (אורך קבוע של כלי AI וכו'). בלי מודל. רק צהוב, לא אדום (judge.FINGERPRINT)
    "fingerprint": check_fingerprint.check,
}

# בדיקות ניסיוניות: גלאים חדשים שעוד לא כוילו. הן רצות רק כשמבקשים אותן במשתנה הסביבה
# EXPERIMENTAL_CHECKS (למשל "detectra,smaug"; run_tests.py עושה את זה לבד).
# התוצאות שלהן חוזרות ב-results ונמדדות, אבל השופט לא רואה אותן (חוק 3 ב-AGENTS.md).
EXPERIMENTAL = {
    "avsync": check_avsync.check,  # המנוע המתמטי: האם הקול עולה ויורד יחד עם התנועה בתמונה. בלי מודל
    # גלאי AI מקומי (מודל של 900MB). היה בשופט עד דצמבר 2026, והמוח שלנו החליף אותו (judge.BRAIN):
    # בסבבים 5 ו-6 המוח תפס יותר זיופים, בלי מודל ובלי 20 השניות שלו. ממשיכים למדוד אותו להשוואה
    "smaug": check_local.make_check("smaug"),
    "detectra": check_local.make_check("detectra"),
    "tropa": check_audio.make_check("tropa"),  # גלאי קול AI
    "voiceguard": check_audio.make_check("voiceguard"),  # גלאי קול AI, קל ומהיר
    "noise": check_noise.check,  # המנוע המתמטי: הרעש של המצלמה (האם הוא מציית לפיזיקה של חיישן). בלי מודל
    "cadence": check_cadence.check,  # המנוע המתמטי: הקצב של חותמות הזמן ותמונות המפתח. רק ffprobe, בלי מודל
    "codec": check_codec.check,  # המנוע המתמטי: פרטי הקידוד (תגיות צבע, HDR, תמונות B, הקול). רק מה ש-ffprobe כבר קרא
}


# בדיקות "מסכמות": רצות אחרי כל השאר, ומקבלות את התוצאות שלהן במקום את הסרטון.
# המוח רץ תמיד, והשופט רואה אותו: הוא יכול להדליק רק צהוב, אף פעם לא אדום (judge.BRAIN).
AFTER = {
    "brain": brain.check,  # המוח: נוסחה שלנו שמשקללת את כל המספרים (checker/brain.py)
}
# המתחרים של המוח: ניסיוניים. רצים רק כשמבקשים אותם ב-EXPERIMENTAL_CHECKS, והשופט לא רואה אותם.
AFTER_EXPERIMENTAL = {
    "brain_small": brain.check_small,  # המוח הקטן: רק המספרים היציבים
    "brain_clean": brain.check_clean,  # מדד הניקיון: ממוצע פשוט, בלי לימוד (נכשל בסבב 6)
}


# בדיקות "כבדות": מודלים מקומיים, תמלול וקריאת טקסט. כל אחת מהן תופסת את כל המעבד, וכשהן רצות
# יחד הן רק מאטות זו את זו. במדידה (משימה 6, 60 סרטונים): התמלול לקח 4 שניות כשרץ לבד,
# ו-27 שניות כשרץ יחד עם Smaug. לכן רק בדיקה כבדה אחת רצה בכל רגע (גם כשכמה אנשים בודקים יחד).
# הבדיקות הקלות, וגם אלה שמחכות לרשת (כמו Sightengine), ממשיכות לרוץ במקביל אליהן.
HEAVY = {"content", "smaug", "watermark", "detectra", "tropa", "voiceguard"}
_heavy_lock = threading.Lock()


def _wanted() -> list:
    """השמות שביקשו במשתנה הסביבה EXPERIMENTAL_CHECKS."""
    return [n.strip() for n in os.getenv("EXPERIMENTAL_CHECKS", "").split(",") if n.strip()]


def active_checks() -> dict:
    """הבדיקות שירוצו עכשיו: הקבועות, ועוד הניסיוניות שביקשו."""
    return {**CHECKS, **{n: EXPERIMENTAL[n] for n in _wanted() if n in EXPERIMENTAL}}


def _safe(name, fn, media) -> CheckResult:
    """בדיקה שנכשלה לא מפילה את כל הדוח.

    גם מודד כמה שניות הבדיקה לקחה, ושם ב-details["run_seconds"] (בשביל משימה 6: מהירות).
    זה הזמן "על השעון" מרגע שהבדיקה התחילה, בלי ההמתנה לתור של הבדיקות הכבדות (ראו _run).
    """
    start = time.perf_counter()
    try:
        result = fn(media)
    except Exception as exc:
        result = CheckResult(name, None, 0.0, ["הבדיקה נכשלה הפעם."], error=str(exc)[:300])
    seconds = round(time.perf_counter() - start, 2)
    try:
        if not isinstance(result.details, dict):  # ליתר ביטחון, אם בדיקה החזירה details=None
            result.details = {}
        result.details["run_seconds"] = seconds
    except Exception:
        pass  # המדידה היא רק תוספת. אסור שהיא תפיל את הדוח
    return result


def _run(name, fn, media) -> CheckResult:
    """מריץ בדיקה אחת. בדיקה כבדה (HEAVY) מחכה בתור עד שהכבדה הקודמת מסיימת."""
    if name in HEAVY:
        with _heavy_lock:
            return _safe(name, fn, media)
    return _safe(name, fn, media)


def analyze(video_path: str, post: dict = None, frames_dir: str = None):
    """מחזיר (verdict, results). results = {שם בדיקה: CheckResult}.

    post: מידע על הפוסט כשהסרטון הגיע מקישור (ראו fetch.summarize_info).
    frames_dir: אם נותנים תיקייה, תמונות המפתח מועתקות אליה לפני שהקבצים הזמניים נמחקים
                (בשביל הגלריה באפליקציה, ראו gallery.py).
    """
    media = prepare(video_path)
    media.post = post or {}
    try:
        if nothing_to_check(media):
            # בלי תמונה ובלי קול אף בדיקה לא יכולה לעבוד, והתשובה הייתה יוצאת צהוב "לא בטוח",
            # כאילו בדקנו משהו. עדיף להגיד בפשטות שזה לא סרטון שאפשר לקרוא.
            # (הקבצים הזמניים עדיין נמחקים, ב-finally למטה)
            raise NotAVideoError(NOT_A_VIDEO)
        checks = active_checks()
        with ThreadPoolExecutor(max_workers=len(checks)) as pool:
            futures = {name: pool.submit(_run, name, fn, media) for name, fn in checks.items()}
            results = {name: fut.result() for name, fut in futures.items()}
        # הבדיקות המסכמות, אחרי שכל השאר סיימו: המוח תמיד, והמתחרים שלו רק כשמבקשים
        after = {**AFTER, **{n: AFTER_EXPERIMENTAL[n] for n in _wanted() if n in AFTER_EXPERIMENTAL}}
        for name, fn in after.items():
            results[name] = _safe(name, fn, results)
        if frames_dir:
            source = results.get("source")
            copy_keyframes(source.details.get("keyframes") if source else [], frames_dir)
        # השופט מקבל רק את הבדיקות הקבועות ואת המוח. הניסיוניות חוזרות ב-results בשביל המדידה.
        return decide({n: r for n, r in results.items() if n in CHECKS or n in AFTER}), results
    finally:
        cleanup(media)


def analyze_url(url: str, frames_dir: str = None):
    """מוריד סרטון מקישור, בודק אותו ומוחק אותו. זורק FetchError עם הודעה בעברית אם ההורדה נכשלה."""
    from .fetch import download, remove

    video_path, workdir, post = download(url)
    try:
        return analyze(video_path, post=post, frames_dir=frames_dir)
    finally:
        remove(workdir)
