"""המנוע המתמטי, חלק 1 (ניסיוני): איך התמונה זזה לאורך הזמן. בלי שום מודל, רק numpy.

הרעיון (ממאמרים מ-2026 על סרטוני AI, ראו PR): בסרטון אמיתי התנועה "מבולגנת". היד רועדת,
המצלמה קופצת, והשינוי בין פריים לפריים לא אחיד. מחוללי AI נוטים לתנועה חלקה ואחידה מדי.
מודדים שלושה מספרים, רק בחשבון על הפיקסלים:

1. רעידות מצלמה (jitter): כמה המצלמה "קופצת". מוצאים בכל זוג פריימים כמה כל התמונה זזה,
   בעזרת התמרת פורייה (phase correlation), ומודדים כמה התזוזה הזו משתנה מפריים לפריים.
   מצלמה ביד = הרבה קפיצות. תנועה "קולנועית" חלקה = מעט.
2. תנודתיות השינוי (volatility): כמה גודל השינוי בין פריימים עולה ויורד. אחיד = חשוד.
   (הגרסה על פיקסלים של הרעיון של המאמר D3, שבמקור משתמש במודל.)
3. דמיון יתר (coherence): הדמיון הכי גבוה בין שני פריימים צמודים. 1.0 = זהים לגמרי.
   (הגרסה על פיקסלים של המאמר על over-coherence.)

אלה השערות! לכן בשלב הזה הבדיקה רק מודדת: היא מחזירה "אין מידע" (None) ושומרת את המספרים,
ו-run_tests.py בודק על הסרטונים המסומנים איזה מספר באמת מבדיל בין אמיתי למזויף.
רק אחרי זה נבנה מהם ציון (ונכייל אותו על מספרים, חוק 3 ב-AGENTS.md).
"""
from __future__ import annotations  # כדי ש-"np.ndarray" בחתימות לא יישבר כשאין numpy

import shutil
import subprocess
import time

try:
    import numpy as np
except ImportError:  # בלי numpy הבדיקה לא רצה (למשל בשלב הסיכום ב-GitHub, שלא מתקין חבילות)
    np = None

from .check_fingerprint import parse_fps
from .types import CheckResult, Media

SIZE = 256  # כל פריים מוקטן לריבוע של 256x256 פיקסלים באפור. מספיק לתנועה, ומהיר מאוד
FPS = 12  # כמה פריימים בשנייה לוקחים מכל קטע (בסרטון איטי יותר: כמה שיש בו, ראו sample_fps)
WINDOW_SECONDS = 2.0  # אורך כל קטע
WINDOW_STARTS = (0.2, 0.5, 0.8)  # שלושה קטעים: ב-20%, 50% ו-80% מאורך הסרטון
MAX_SECONDS = 90  # כמו ב-preprocess: מסתכלים רק על 90 השניות הראשונות
MIN_FRAMES = 6  # פחות מזה בקטע = אי אפשר למדוד (מתחת ל-3 פריימים בשנייה, קטע של 2 שניות קצר מדי)
# פריים ש"כמעט לא משתנה" בתוכו (סטיית תקן של פחות מדרגת אפור אחת מתוך 255): מסך שחור או צבע אחד.
# בפריים כזה אין צורה, אז אין משמעות לדמיון בינו לבין הפריים הבא
FLAT_STD = 1.0


def _video_stream(metadata: dict) -> dict:
    """ערוץ הווידאו הראשון בפלט של ffprobe, או {} אם אין."""
    streams = (metadata or {}).get("streams") or []
    return next((s for s in streams if s.get("codec_type") == "video"), {})


def sample_fps(metadata: dict) -> float:
    """כמה פריימים בשנייה לבקש מ-ffmpeg: FPS, או פחות אם בסרטון עצמו יש פחות.

    היה באג: סרטון של תמונה אחת בשנייה קיבל מ-ffmpeg כל תמונה 12 פעמים, והתנועה נראתה "קפואה"
    (דמיון 1.0), כמו אצל AI. קצב לא ידוע או 12 ומעלה = FPS, בדיוק כמו קודם.
    """
    video = _video_stream(metadata)
    source = parse_fps(video.get("avg_frame_rate")) or parse_fps(video.get("r_frame_rate"))
    return source if source and source < FPS else FPS


def too_few_reason(metadata: dict, what: str) -> str:
    """ההסבר בעברית כשאין מספיק פריימים. what: "תנועה" או "צבע"."""
    streams = (metadata or {}).get("streams") or []
    if streams and not _video_stream(metadata):  # ffprobe מצא ערוצים, ואף אחד מהם לא תמונה
        return f"בקובץ הזה אין תמונה, רק קול, אז אין כאן {what} למדוד."
    if sample_fps(metadata) < FPS:
        return f"בסרטון יש מעט מדי תמונות בכל שנייה כדי למדוד בו {what}."
    return f"הסרטון קצר מדי כדי למדוד בו {what}."


def read_frames(video_path: str, start: float, seconds: float = WINDOW_SECONDS, fps: float = FPS) -> np.ndarray:
    """פריימים באפור מקטע אחד של הסרטון, כמערך numpy בצורה (מספר פריימים, 256, 256)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-i", video_path, "-t", f"{seconds:.2f}",
           "-vf", f"fps={fps:g},scale={SIZE}:{SIZE},format=gray", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=60).stdout
    n = len(out) // (SIZE * SIZE)
    return np.frombuffer(out[: n * SIZE * SIZE], dtype=np.uint8).reshape(n, SIZE, SIZE).astype(np.float32)


_window = None


def _hanning():
    """חלון "האנינג": מחליש את קצוות התמונה, כדי שהקצוות לא יבלבלו את התמרת פורייה. מחושב פעם אחת."""
    global _window
    if _window is None:
        _window = np.outer(np.hanning(SIZE), np.hanning(SIZE)).astype(np.float32)
    return _window


def _refine(left, mid, right) -> float:
    """דיוק מתחת לפיקסל: מעבירים פרבולה דרך שלוש נקודות סביב השיא ומוצאים את הקודקוד."""
    denom = left - 2 * mid + right
    return 0.0 if denom == 0 else 0.5 * (left - right) / denom


def shift_between(a: np.ndarray, b: np.ndarray):
    """בכמה פיקסלים כל התמונה זזה בין פריים a לפריים b (phase correlation). מחזיר (dx, dy).

    המתמטיקה: הזזה של תמונה = שינוי פאזה בהתמרת פורייה. מחלקים את המכפלה של שתי ההתמרות
    בגודל שלה, כך שנשארת רק הפאזה, ומחזירים לתמונה. מתקבל "שיא" בדיוק במקום של ההזזה.
    """
    fa = np.fft.fft2((a - a.mean()) * _hanning())
    fb = np.fft.fft2((b - b.mean()) * _hanning())
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.ifft2(cross).real
    y, x = np.unravel_index(np.argmax(corr), corr.shape)
    h, w = corr.shape
    dy = y + _refine(corr[y - 1, x], corr[y, x], corr[(y + 1) % h, x])
    dx = x + _refine(corr[y, x - 1], corr[y, x], corr[y, (x + 1) % w])
    # שיא אחרי האמצע = הזזה שלילית (ההתמרה "מתגלגלת" מסביב לתמונה)
    if dy > h / 2:
        dy -= h
    if dx > w / 2:
        dx -= w
    return float(dx), float(dy)


def camera_jitter(frames: np.ndarray) -> float:
    """כמה המצלמה קופצת: השורש של ממוצע הריבועים של השינוי בהזזה בין זוגות פריימים צמודים."""
    shifts = np.array([shift_between(frames[i], frames[i + 1]) for i in range(len(frames) - 1)])
    changes = np.diff(shifts, axis=0)  # התאוצה של המצלמה (נגזרת שנייה של המסלול שלה)
    return float(np.sqrt((changes ** 2).sum(axis=1).mean()))


def change_volatility(frames: np.ndarray) -> float:
    """כמה גודל השינוי בין פריימים עולה ויורד, ביחס לגודל השינוי הממוצע (בלי יחידות)."""
    steps = np.sqrt(((frames[1:] - frames[:-1]) ** 2).mean(axis=(1, 2)))  # גודל השינוי בכל צעד
    return float(np.diff(steps).std() / (steps.mean() + 1e-6))


def small_volatility(frames: np.ndarray) -> float:
    """כמו המאמר D3: מקטינים כל פריים ל-32x32 (ממוצע של ריבועי 8x8), מודדים את גודל השינוי
    בין פריימים, ולוקחים את סטיית התקן של "התאוצה" שלו. תמונה קטנה = פחות רעש של דחיסה."""
    n = len(frames)
    small = frames.reshape(n, 32, SIZE // 32, 32, SIZE // 32).mean(axis=(2, 4))
    steps = np.sqrt(((small[1:] - small[:-1]) ** 2).mean(axis=(1, 2)))
    return float(np.diff(steps).std())


def max_coherence(frames: np.ndarray):
    """הדמיון הכי גבוה בין שני פריימים צמודים (מקדם מתאם של פירסון, 1.0 = זהים).

    זוג שבו אחד הפריימים שטוח (שחור או צבע אחד) לא נספר: היה באג שבו שני פריימים שחורים זהים
    קיבלו דמיון 0 (חלוקה בכמעט אפס). וגם לא סופרים אותם כ"זהים" (1.0): פתיחה שחורה בסרטון אמיתי
    הייתה נראית אז כמו AI (חוק 3). אם לא נשאר אף זוג: None, "אין מידע".
    """
    flat = frames.reshape(len(frames), -1)
    textured = flat.std(axis=1) >= FLAT_STD  # לכל פריים: האם יש בו צורה בכלל
    flat = flat - flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1) + 1e-6
    sims = (flat[1:] * flat[:-1]).sum(axis=1) / (norms[1:] * norms[:-1])
    keep = textured[1:] & textured[:-1]
    return float(sims[keep].max()) if keep.any() else None


def window_features(frames: np.ndarray):
    """שלושת המספרים לקטע אחד, או None אם יש בו מעט מדי פריימים."""
    if len(frames) < MIN_FRAMES:
        return None
    return {"jitter": camera_jitter(frames), "volatility": change_volatility(frames),
            "coherence": max_coherence(frames), "volatility_small": small_volatility(frames)}


def combine(windows: list) -> dict:
    """החציון של כל מספר על פני הקטעים (חציון ולא ממוצע, כדי שקטע מוזר אחד לא ישנה הכול).

    קטע שבו מספר יצא None (למשל דמיון בקטע שחור) לא נספר. אין אף ערך = None.
    """
    out = {}
    for key in windows[0]:
        values = [w[key] for w in windows if w[key] is not None]
        out[key] = round(float(np.median(values)), 4) if values else None
    return out


def window_starts(duration) -> list:
    """מאיפה מתחילים הקטעים (בשניות). סרטון קצר מקטע אחד = קטע אחד מההתחלה."""
    span = min(duration or 0, MAX_SECONDS)
    if span <= WINDOW_SECONDS * 1.5:
        return [0.0]
    return [round(min(span * p, span - WINDOW_SECONDS), 2) for p in WINDOW_STARTS]


def check(media: Media) -> CheckResult:
    if np is None:
        return CheckResult("motion", None, 0.0, ["בדיקת התנועה לא מותקנת כאן."], error="not installed: numpy")
    if not shutil.which("ffmpeg"):
        return CheckResult("motion", None, 0.0, ["בדיקת התנועה לא מותקנת כאן."], error="not installed: ffmpeg")
    start = time.time()
    try:
        fps = sample_fps(media.metadata)
        windows = []
        for t in window_starts(media.duration):
            # סרטון רגיל (12 פריימים בשנייה ומעלה): בדיוק אותה קריאה כמו לפני התיקון, אותם מספרים
            frames = read_frames(media.video_path, t) if fps == FPS else read_frames(media.video_path, t, fps=fps)
            features = window_features(frames)
            if features:
                windows.append(features)
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return CheckResult("motion", None, 0.0, ["לא הצלחנו למדוד את התנועה בסרטון הפעם."],
                           error=f"{type(exc).__name__}: {exc}"[:300])
    if not windows:
        return CheckResult("motion", None, 0.0, [too_few_reason(media.metadata, "תנועה")], error="too few frames")

    details = {**combine(windows), "windows": len(windows), "seconds": round(time.time() - start, 2)}
    # בשלב הזה רק מודדים: אין ציון עד שנראה על הסרטונים המסומנים איזה מספר באמת עובד
    return CheckResult("motion", None, 0.0, ["מדדנו את התנועה בסרטון (בדיקה ניסיונית, עוד לא משפיעה על התשובה)."],
                       details=details)
