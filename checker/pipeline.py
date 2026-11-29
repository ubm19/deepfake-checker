"""מריץ את כל הבדיקות במקביל, מעביר לשופט, ומוחק את הקבצים הזמניים."""
from concurrent.futures import ThreadPoolExecutor

from . import check_audio, check_content, check_image, check_signature, check_source
from .judge import decide
from .preprocess import cleanup, prepare
from .types import CheckResult

CHECKS = {
    "signature": check_signature.check,
    "source": check_source.check,
    "image": check_image.check,
    "audio": check_audio.check,
    "content": check_content.check,
}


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
        with ThreadPoolExecutor(max_workers=len(CHECKS)) as pool:
            futures = {name: pool.submit(_safe, name, fn, media) for name, fn in CHECKS.items()}
            results = {name: fut.result() for name, fut in futures.items()}
        return decide(results), results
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
