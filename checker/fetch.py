"""הורדת סרטון מקישור (טיקטוק, X, יוטיוב, פייסבוק ועוד) בעזרת yt-dlp.

ככה המשתמש לא צריך להוריד ולהעלות קבצים: מדביקים קישור וזהו.
הסרטון נשמר בתיקייה זמנית ונמחק בסוף הבדיקה.
"""
import os
import shutil
import tempfile
from urllib.parse import urlparse

from . import tiktok_label
from .tiktok_label import has_ai_label

MAX_SECONDS = 600  # עד 10 דקות (בודקים בפועל את הדקה וחצי הראשונות)
MAX_BYTES = 150 * 1024 * 1024
FORMAT = "b[height<=720]/bv*[height<=720]+ba/b/bv*+ba"  # איכות עד 720p, מספיק לבדיקה


class FetchError(Exception):
    """שגיאה עם הודעה בעברית שאפשר להציג למשתמש כמו שהיא."""


def is_url(text: str) -> bool:
    try:
        parsed = urlparse((text or "").strip())
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def blocked_message(site: str) -> str:
    """ההודעה כשהאתר חוסם את השרת שלנו (ולא בגלל הסרטון עצמו).

    הסרטון לא פרטי ולא נמחק, ולכן אין טעם לנסות שוב את אותו קישור. מה שעוזר: קישור לאותו
    סרטון מאתר אחר, או להעלות את הקובץ (למשל סרטון שקיבלו בוואטסאפ ושמור בטלפון).
    """
    return (f"{site} חוסם כרגע הורדות מהשרת שלנו, ולכן לא הצלחנו להוריד את הסרטון. "
            "נסו קישור לאותו סרטון מטיקטוק, מ-X או מפייסבוק. "
            "אם הסרטון שמור אצלכם (למשל קיבלתם אותו בוואטסאפ), אפשר להעלות אותו כקובץ "
            "ב\"או: העלאת קובץ סרטון\".")


def friendly_error(message: str) -> str:
    """מתרגם שגיאה טכנית של yt-dlp להסבר קצר בעברית."""
    m = (message or "").lower()
    if "no video could be found" in m:
        return "לא מצאנו סרטון בפוסט הזה (אולי הוא נמחק, או שצריך להתחבר כדי לראות אותו)."
    # יוטיוב מבקש מהשרת "Sign in to confirm you're not a bot". זו חסימה של השרת, לא סרטון פרטי,
    # ולכן הבדיקה הזו באה לפני הבדיקה של "sign in" למטה. גם 429 (יותר מדי בקשות) הוא חסימה כזו.
    if "not a bot" in m or "too many requests" in m or "http error 429" in m:
        return blocked_message("יוטיוב" if "youtube" in m else "האתר")
    if any(w in m for w in ("sign in", "login", "log in", "cookies", "private", "authentication")):
        return ("האתר דורש התחברות או שהסרטון פרטי, ולכן לא הצלחנו להוריד אותו. "
                "נסו קישור אחר לאותו סרטון (למשל מטיקטוק או מ-X).")
    if "unsupported url" in m:
        return "לא מצאנו סרטון בקישור הזה. העתיקו את הקישור של הפוסט עצמו, לא של עמוד או חיפוש."
    if any(w in m for w in ("404", "not found", "removed", "unavailable", "deleted", "does not exist")):
        return "הסרטון כבר לא זמין בקישור הזה (אולי נמחק)."
    if "max-filesize" in m or "larger than" in m:
        return "הסרטון גדול מדי לבדיקה."
    return "לא הצלחנו להוריד סרטון מהקישור הזה."


POST_FIELDS = ("title", "description", "uploader", "uploader_id", "channel",
               "upload_date", "timestamp", "webpage_url", "extractor_key", "tags")


def summarize_info(info: dict) -> dict:
    """שומר רק את מה שצריך מהמידע ש-yt-dlp מחזיר על הפוסט (תאריך, כותרת, תיאור, חשבון, תגיות)."""
    info = info or {}
    post = {k: info.get(k) for k in POST_FIELDS if info.get(k)}
    flags = info.get("dfc_ai_flags")  # תווית ה-AI של טיקטוק, אם נמצאה (ראו tiktok_label.py)
    if flags:
        post["platform_ai_flags"] = {str(k): str(v)[:200] for k, v in flags.items()}
        post["platform_ai_label"] = has_ai_label(flags)
    if isinstance(post.get("description"), str):
        post["description"] = post["description"][:2000]
    if post.get("tags"):
        post["tags"] = [str(t) for t in post["tags"]][:30]
    return post


def remove(workdir: str) -> None:
    shutil.rmtree(workdir, ignore_errors=True)


def download(url: str):
    """מוריד את הסרטון. מחזיר (נתיב הקובץ, תיקייה זמנית, מידע על הפוסט).

    בסוף קוראים ל-remove(תיקייה).
    """
    url = (url or "").strip()
    if not is_url(url):
        raise FetchError("זה לא נראה כמו קישור. העתיקו את הקישור המלא, שמתחיל ב-https://")
    try:
        import yt_dlp
    except ImportError as exc:
        raise FetchError("הורדה מקישור לא זמינה כאן (חסרה הספרייה yt-dlp).") from exc
    tiktok_label.install()  # כדי שנקבל גם את תווית ה-AI של טיקטוק (לא משנה שום דבר אחר בהורדה)

    workdir = tempfile.mkdtemp(prefix="dfc_dl_")

    def too_long(info, *, incomplete=False):
        duration = info.get("duration")
        if duration and duration > MAX_SECONDS:
            return f"too long ({duration}s)"
        return None

    options = {
        "outtmpl": os.path.join(workdir, "video.%(ext)s"),
        "format": FORMAT,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "playlist_items": "1",
        "max_filesize": MAX_BYTES,
        "match_filter": too_long,
        "socket_timeout": 30,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True) or {}
    except Exception as exc:
        remove(workdir)
        raise FetchError(friendly_error(str(exc))) from exc

    files = [os.path.join(workdir, f) for f in os.listdir(workdir)
             if not f.endswith((".part", ".ytdl", ".json"))]
    if not files:
        remove(workdir)
        duration = info.get("duration")
        if duration and duration > MAX_SECONDS:
            raise FetchError(f"הסרטון ארוך מדי ({int(duration)} שניות). כרגע בודקים סרטונים של עד 10 דקות.")
        raise FetchError("לא הצלחנו להוריד סרטון מהקישור הזה (אולי הוא גדול מדי).")

    return max(files, key=os.path.getsize), workdir, summarize_info(info)
