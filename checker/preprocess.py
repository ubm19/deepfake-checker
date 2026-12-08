"""עיבוד מקדים: חיתוך תמונות מפתח והפרדת הקול בעזרת ffmpeg."""
import json
import os
import shutil
import subprocess
import tempfile

from .types import Media

MAX_SECONDS = 90  # הגרסה הראשונה מיועדת לסרטונים קצרים
DEFAULT_FRAMES = 6

# גבולות זמן (בשניות) לכל קריאה ל-ffprobe/ffmpeg. קובץ שבור או זדוני יכול לתקוע את ffmpeg לתמיד,
# ובלי גבול הבדיקה כולה (ואיתה האפליקציה) הייתה נתקעת איתו. הגבולות נדיבים בכוונה, כי שרת איטי
# (כמו המעבד של Hugging Face Space) חייב לסיים גם סרטון טלפון רגיל של 90 שניות בלי להגיע אליהם.
# נמדד על 2 מעבדים, סרטון 1080x1920 של 90 שניות: ffprobe 0.04 שניות, תמונת מפתח 0.15, הקול 0.3.
# גם בסרטון שאפשר לקפוץ בו רק להתחלה (ולכן כדי להגיע לשנייה 82 צריך לפענח את כל מה שלפניה) זה 3.7.
PROBE_TIMEOUT = 30   # כל קריאה ל-ffprobe
FRAME_TIMEOUT = 30   # כל תמונת מפתח
AUDIO_TIMEOUT = 120  # הוצאת הקול (עד 90 שניות שלו)
TIMED_OUT = -1       # ה-returncode ש-_run מחזיר כשנגמר הזמן

# כשמהקובץ לא יצא שום דבר לבדוק (ראו nothing_to_check). ההודעה מוצגת למשתמש כמו שהיא.
NOT_A_VIDEO = ("לא הצלחנו לקרוא את הקובץ הזה כסרטון. אולי זו תמונה, מסמך, או סרטון שלא ירד עד הסוף. "
               "נסו להעלות קובץ וידאו (למשל mp4), או להדביק קישור לסרטון.")


class NotAVideoError(Exception):
    """הקובץ לא נקרא כסרטון: אין בו אף תמונה וגם לא קול. ההודעה כתובה בעברית, בשביל המשתמש."""


def nothing_to_check(media: Media) -> bool:
    """True כשלא יצא מהקובץ שום דבר לבדוק: אף תמונת מפתח, וגם לא קול.

    נבדק על קבצים אמיתיים: קובץ טקסט, PDF, תמונה בודדת וסרטון שנקטע באמצע נותנים 0 תמונות
    ובלי קול. סרטון רגיל, וגם סרטון בלי קול, נותנים 6 תמונות. קובץ קול בלי תמונה עדיין נבדק
    (למשל תמלול ודפוסי הונאה), ולכן הוא לא נחשב "שום דבר".
    """
    return not media.keyframes and not media.audio_path


def _run(cmd, timeout):
    """מריץ ffprobe/ffmpeg ומחזיר את התוצאה. לא נתקע לתמיד, ולא זורק שגיאה כשנגמר הזמן.

    stdin=DEVNULL (כמו -nostdin): ffmpeg מקשיב למקלדת תוך כדי עבודה (למשל q = לעצור). כשהאפליקציה
    רצה ברקע זה יכול לעצור אותו, וכשמזינים לה קלט מצינור הוא "בולע" את הקלט הזה בתור מקשים.
    """
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        # נגמר הזמן, ו-subprocess.run כבר הרג את ffmpeg. מחזירים תוצאה ריקה במקום לזרוק שגיאה, וכל
        # מקום שקרא לנו ממשיך כאילו ffmpeg לא הוציא כלום: בלי מידע על הקובץ, בלי אורך, בלי התמונה
        # הזאת, או בלי קול. אם לא יצא כלום בכלל, analyze כבר אומר בעברית שזה לא סרטון שאפשר לקרוא.
        return subprocess.CompletedProcess(cmd, TIMED_OUT, stdout="", stderr="timeout")


def duration_from_packets(video_path: str):
    """האורך לפי חותמות הזמן של התמונה, כשבקובץ עצמו לא כתוב אורך. מחזיר שניות, או None.

    הקלטות מהדפדפן (MediaRecorder, קבצי WebM) נשמרות בלי אורך. בלי אורך לא לקחנו מהן אף תמונת
    מפתח, ובלי קול הן אפילו קיבלו "זה לא סרטון". כאן ffprobe קורא רק את חותמות הזמן של המנות
    (packets), בלי לפענח את התמונה, ולכן זה מהיר: פחות מעשירית שנייה גם לסרטון של 90 שניות.
    חותמת הזמן האחרונה היא תחילת התמונה האחרונה, כלומר קצת פחות מהאורך המלא. זה בסדר: תמונות
    המפתח נלקחות לפני הסוף, אז אף פעם לא נבקש תמונה שאחרי סוף הסרטון.
    """
    probe = _run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                  "-show_entries", "packet=pts_time", "-of", "csv=p=0", video_path], timeout=PROBE_TIMEOUT)
    last = 0.0
    for line in (probe.stdout or "").splitlines():
        try:
            last = max(last, float(line.split(",")[0]))  # לפעמים יש פסיק בסוף השורה
        except ValueError:
            pass  # שורה ריקה או "N/A"
    return last or None  # תמונה בודדת (חותמת 0) = אין אורך


def prepare(video_path: str, n_frames: int = DEFAULT_FRAMES) -> Media:
    """מחזיר Media עם תמונות מפתח וקובץ קול בתיקייה זמנית."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg לא מותקן. ב-Colab הוא מותקן מראש; במחשב צריך להתקין אותו.")
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    workdir = tempfile.mkdtemp(prefix="dfc_")

    probe = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", video_path,
    ], timeout=PROBE_TIMEOUT)
    try:
        metadata = json.loads(probe.stdout or "{}")
    except json.JSONDecodeError:
        metadata = {}

    duration = None
    try:
        duration = float(metadata.get("format", {}).get("duration") or 0) or None
    except (TypeError, ValueError):
        pass
    has_video = any(s.get("codec_type") == "video" for s in metadata.get("streams") or [])
    if duration is None and has_video:
        duration = duration_from_packets(video_path)  # למשל הקלטה מהדפדפן, שנשמרה בלי אורך

    # תמונות מפתח במרווחים שווים לאורך הסרטון (או 90 השניות הראשונות)
    keyframes = []
    span = min(duration or 0, MAX_SECONDS)
    if span > 0:
        for i in range(n_frames):
            t = span * (i + 0.5) / n_frames
            out = os.path.join(workdir, f"frame_{i}.jpg")
            done = _run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", video_path,
                         "-frames:v", "1", "-q:v", "2", "-y", out], timeout=FRAME_TIMEOUT)
            # נתקע: מדלגים על התמונה הזאת (גם אם נשאר ממנה קובץ חלקי) וממשיכים לבאה
            if done.returncode != TIMED_OUT and os.path.exists(out) and os.path.getsize(out) > 0:
                keyframes.append(out)

    # הקול: מונו, 16kHz, עד 90 שניות (הפורמט שרוב מודלי הקול מצפים לו)
    audio_path = os.path.join(workdir, "audio.wav")
    done = _run(["ffmpeg", "-v", "error", "-i", video_path, "-t", str(MAX_SECONDS),
                 "-vn", "-ac", "1", "-ar", "16000", "-y", audio_path], timeout=AUDIO_TIMEOUT)
    # נתקע: בלי קול. קובץ קול שנקטע באמצע עלול להיות שבור (cleanup ימחק אותו בסוף)
    if done.returncode == TIMED_OUT or not (os.path.exists(audio_path) and os.path.getsize(audio_path) > 1000):
        audio_path = None

    return Media(video_path=video_path, workdir=workdir, keyframes=keyframes,
                 audio_path=audio_path, duration=duration, metadata=metadata)


def cleanup(media: Media) -> None:
    """מוחק את כל הקבצים הזמניים. נקרא תמיד בסוף בדיקה (פרטיות)."""
    shutil.rmtree(media.workdir, ignore_errors=True)
