"""המנוע המתמטי, חלק 3ב (ניסיוני): האם הקול זז יחד עם התמונה? בלי שום מודל, רק numpy ו-ffmpeg.

הרעיון: בצילום אמיתי, הקולות באים מדברים שזזים. דיבור בא יחד עם פה וראש שזזים, וטריקת דלת
באה יחד עם קפיצה בתמונה. לכן עוצמת הקול וכמות השינוי בתמונה נוטות לעלות ולרדת יחד, כמעט בלי
השהיה. מחוללי AI שיוצרים גם קול (Veo 3, Sora 2), וקול משובט שהודבק על צילום אמיתי (הזיופים
הכי קשים בסבבים 7-8: קיבלו רק 52-71%, כי רוב התמונה אמיתית), אולי מתואמים פחות, או באיחור.

בכל עשירית שנייה, ב-20 השניות הראשונות, מודדים שני דברים:
- תמונה: כמה התמונה השתנתה (ממוצע ההפרש בין פריים לפריים הבא, בפריימים אפורים קטנים של 64x64).
- קול: העוצמה של הקול (בדציבלים) באותה עשירית שנייה בדיוק.
ואז ארבעה מספרים (sync_numbers):
1. corr0: המתאם (קורלציה של פירסון) בין שתי הרשימות, בלי השהיה. 1 = עולים ויורדים יחד.
2. peak: המתאם הכי גבוה, כשמזיזים את הקול עד חצי שנייה קדימה או אחורה.
3. lag: בכמה שניות צריך להזיז כדי להגיע ל-peak. חיובי = הקול מגיע אחרי התמונה.
4. sharpness: כמה ה-peak בולט מעל החציון של כל ההזזות. "שיא חד" = קשר ממשי, לא מקרה.

אזהרה: מוזיקת רקע, קריינות וחיתוכים בין צילומים שוברים את הרעיון (הקול לא בא ממה שרואים).
ועוד: בסרטון קצר יש פחות מדידות, ואז גם בלי שום קשר ה-peak יוצא גבוה יותר במקרה. סרטוני AI
קצרים, ולכן שומרים גם את מספר המדידות (samples), כדי לבדוק שלא מודדים בעצם רק את האורך.
לכן זו השערה בלבד: הבדיקה רק מודדת (fake_score=None), ו-run_tests.py בודק אם היא מבדילה.
"""
from __future__ import annotations  # כדי ש-"np.ndarray" בחתימות לא יישבר כשאין numpy

import shutil
import subprocess
import time

try:
    import numpy as np
except ImportError:  # בלי numpy הבדיקה לא רצה (למשל בשלב הסיכום ב-GitHub, שלא מתקין חבילות)
    np = None

from . import check_voice as voice  # שימוש חוזר: קריאת קובץ ה-wav
from .types import CheckResult, Media

SIZE = 64  # פריים אפור קטן של 64x64: מספיק כדי לראות כמה התמונה זזה, ומהיר מאוד
FPS = 10  # עשר מדידות בשנייה, גם לתמונה וגם לקול
MAX_SECONDS = 20  # רק 20 השניות הראשונות. ffmpeg חייב לפענח כל פריים: דקה של סרטון טלפון (1080x1920,
                  # 30 פריימים בשנייה) לקחה 5.9 שניות של מעבד, 30 שניות 3.2, ו-20 שניות 2.0
MAX_LAG = 0.5  # מחפשים השהיה של עד חצי שנייה לכל כיוון
MIN_SAMPLES = 30  # פחות מ-30 מדידות (3 שניות) = אי אפשר למדוד
FLAT = 1e-6  # רשימה שסטיית התקן שלה קטנה מזה היא "שטוחה": אין בה עלייה וירידה
STEADY_DB = 0.1  # קול שהעוצמה שלו זזה פחות מזה (סטיית תקן, dB) הוא קבוע, למשל צפצוף אחיד. האוזן לא שומעת הבדל כזה
FLOOR_DB = 50  # שקט עמוק מ-50dB מתחת לחלקים הרועשים נחשב שקט רגיל (גם שקט דיגיטלי מוחלט)
SILENT_DB = -80.0  # אם גם החלק הכי רועש חלש מזה, אין קול (כמו "שקט דיגיטלי" ב-check_voice)


def read_frames(video_path: str) -> np.ndarray:
    """הפריימים של 20 השניות הראשונות, 10 בשנייה, באפור 64x64. בקריאה אחת ל-ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", video_path, "-t", str(MAX_SECONDS), "-an", "-sn",
           "-vf", f"fps={FPS},scale={SIZE}:{SIZE},format=gray", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=60).stdout
    n = len(out) // (SIZE * SIZE)
    return np.frombuffer(out[: n * SIZE * SIZE], dtype=np.uint8).reshape(n, SIZE, SIZE).astype(np.float32)


def motion_envelope(frames: np.ndarray) -> np.ndarray:
    """כמה התמונה השתנתה בכל עשירית שנייה: ממוצע ההפרש המוחלט בין כל פריים לפריים שאחריו.

    לוקחים לוג, כדי שחיתוך בין צילומים (קפיצה ענקית) לא יכריע לבד את כל החישוב.
    """
    return np.log1p(np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2)))


def sound_envelope(audio: np.ndarray, rate: int = voice.RATE) -> np.ndarray:
    """עוצמת הקול (dB) בכל עשירית שנייה, באותו שעון כמו motion_envelope.

    המדידה מספר i של התמונה היא השינוי עד הפריים i+1. ffmpeg בוחר לכל פריים את התמונה הקרובה
    לזמן שלו, ולכן השינוי הזה קרה בחלון של עשירית שנייה שהאמצע שלו הוא הפריים i+1.
    לכן גם הקול נמדד בחלונות שהאמצע שלהם על הפריימים: מדלגים על חצי חלון בהתחלה.
    """
    hop = rate // FPS  # 1600 דגימות = עשירית שנייה
    audio = audio[hop // 2:]
    n = len(audio) // hop
    if n == 0:
        return np.zeros(0)
    power = (audio[: n * hop].astype(np.float64).reshape(n, hop) ** 2).mean(axis=1)
    db = 10 * np.log10(power + 1e-10)  # +1e-10: בלי זה, שקט מוחלט נותן לוג של 0 = מינוס אינסוף
    return np.maximum(db, np.percentile(db, 95) - FLOOR_DB)


def start_gap(metadata: dict) -> float:
    """בכמה שניות הקול מתחיל אחרי התמונה בקובץ (לפי ffprobe). כמעט תמיד בערך 0.

    חשוב, כי קובץ ה-wav "שוכח" את זה ומתחיל תמיד מהצליל הראשון. בלי התיקון, קול שמתחיל
    בקובץ חצי שנייה אחרי התמונה היה נראה כמו קול שמקדים את התמונה בחצי שנייה.
    """
    starts = {}
    for stream in (metadata or {}).get("streams") or []:
        kind = stream.get("codec_type")
        if kind in ("video", "audio") and kind not in starts:
            try:
                starts[kind] = float(stream.get("start_time"))
            except (TypeError, ValueError):
                pass
    return starts["audio"] - starts["video"] if len(starts) == 2 else 0.0


def align(motion: np.ndarray, sound: np.ndarray, gap: float):
    """מזיז את אחת הרשימות לפי start_gap, כך ששתיהן מתחילות באותו רגע. מחזיר (תמונה, קול)."""
    shift = int(round(gap * FPS))
    if shift > 0:  # הקול מתחיל מאוחר יותר: המדידה הראשונה שלו שייכת לתמונה מספר shift
        motion = motion[shift:]
    elif shift < 0:
        sound = sound[-shift:]
    return motion, sound


def _corr(a: np.ndarray, b: np.ndarray):
    """מתאם של פירסון בין שתי רשימות, או None אם אחת מהן שטוחה."""
    if a.std() < FLAT or b.std() < FLAT:
        return None
    return float(np.clip(np.corrcoef(a, b)[0, 1], -1.0, 1.0))


def sync_numbers(motion, sound, fps: int = FPS) -> dict:
    """ארבעת המספרים (ראו למעלה). כשאי אפשר למדוד (קצר מדי, רשימה שטוחה): כולם None."""
    motion = np.asarray(motion, dtype=np.float64)
    sound = np.asarray(sound, dtype=np.float64)
    n = min(len(motion), len(sound))
    empty = {"corr0": None, "peak": None, "lag": None, "sharpness": None}
    motion, sound = motion[:n], sound[:n]
    if n < MIN_SAMPLES or not (np.isfinite(motion).all() and np.isfinite(sound).all()):
        return empty
    biggest = int(round(MAX_LAG * fps))
    corrs = {}  # הזזה (במדידות) -> מתאם. הזזה חיובית = משווים את התמונה לקול שבא אחריה
    for lag in range(-biggest, biggest + 1):
        if lag >= 0:
            c = _corr(motion[: n - lag], sound[lag:])
        else:
            c = _corr(motion[-lag:], sound[: n + lag])
        if c is not None:
            corrs[lag] = c
    if 0 not in corrs:
        return empty
    # המתאם הכי גבוה. בתיקו מנצחת ההזזה הקטנה יותר
    best = max(corrs, key=lambda lag: (corrs[lag], -abs(lag)))
    return {"corr0": round(corrs[0], 4), "peak": round(corrs[best], 4), "lag": round(best / fps, 2),
            "sharpness": round(corrs[best] - float(np.median(list(corrs.values()))), 4)}


def _skip(reason: str, error: str) -> CheckResult:
    return CheckResult("avsync", None, 0.0, [reason], error=error)


def check(media: Media) -> CheckResult:
    if np is None:
        return _skip("בדיקת הקול מול התמונה לא מותקנת כאן.", "not installed: numpy")
    if not media.audio_path:
        return _skip("אין קול בסרטון, אז אין מה להשוות לתמונה.", "no audio")
    if not shutil.which("ffmpeg"):
        return _skip("בדיקת הקול מול התמונה לא מותקנת כאן.", "not installed: ffmpeg")
    start = time.time()
    try:
        sound = sound_envelope(voice.read_wav(media.audio_path))
        if len(sound) == 0 or sound.max() < SILENT_DB or sound.std() < STEADY_DB:
            return _skip("הקול בסרטון שקט או קבוע, אז אין מה להשוות לתמונה.", "no audio")
        frames = read_frames(media.video_path)
        if len(frames) < MIN_SAMPLES + 1:  # 31 פריימים = 30 שינויים
            return _skip("הסרטון קצר מדי כדי להשוות בו קול ותמונה.", "too few frames")
        gap = start_gap(media.metadata)
        motion, sound = align(motion_envelope(frames), sound, gap)
        if min(len(motion), len(sound)) < MIN_SAMPLES:
            return _skip("הקול קצר מדי כדי להשוות אותו לתמונה.", "too short")
        if motion.std() < FLAT:
            return _skip("התמונה בסרטון לא זזה, אז אין מה להשוות לקול.", "too few frames")
        numbers = sync_numbers(motion, sound)
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return _skip("לא הצלחנו להשוות את הקול לתמונה הפעם.", f"{type(exc).__name__}: {exc}"[:300])
    if numbers["peak"] is None:  # לא אמור לקרות אחרי הבדיקות למעלה, אבל ליתר ביטחון
        return _skip("הקול קצר מדי כדי להשוות אותו לתמונה.", "too short")

    details = {**numbers, "samples": min(len(motion), len(sound)), "start_gap": round(gap, 3),
               "seconds": round(time.time() - start, 2)}
    # בשלב הזה רק מודדים: אין ציון עד שנראה בכל סבבי הבדיקה שזה באמת מבדיל (חוק 3)
    return CheckResult("avsync", None, 0.0, ["מדדנו אם הקול והתמונה זזים יחד (בדיקה ניסיונית, עוד לא משפיעה על התשובה)."],
                       details=details)
