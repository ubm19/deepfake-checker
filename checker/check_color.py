"""המנוע המתמטי, חלק 2 (ניסיוני): צבע, אור ו"רתיחה". בלי שום מודל, רק numpy.

כמו בחלק 1 (check_motion.py), גם כאן מודדים מספרים לפי השערות ממחקרים. סרטונים ברשתות
חברתיות דחוסים, ולכן בחרנו רק סימנים "גסים" שהדחיסה לא מוחקת:

1. הבהוב בהירות (flicker): כמה הבהירות של כל התמונה קופצת מפריים לפריים, מעבר לשינוי האיטי.
   ב-AI לפעמים כל התמונה "נושמת".
2. נדידת צבע (drift): אותו דבר לגוון של כל התמונה.
3. פיקסלים שרופים ושחורים (clip): כמה מהתמונה לבן מלא או שחור מלא. מצלמה אמיתית "נשרפת"
   באור חזק. מחולל AI מצייר תאורה "מושלמת".
4. עוצמת צבע ורוויה (chroma, saturation): סרטוני AI נוטים לצבעים חזקים ונקיים מדי.
5. "רתיחה" (boiling): באזורים שטוחים (קיר, שמיים) מיישרים את התמונה לפי תזוזת המצלמה, ואז
   מודדים כמה הם עדיין זזים. קיר אמיתי עומד במקום. אצל AI הוא לפעמים "רותח".
6. שיפוע הספקטרום (spectral slope): כמה פרטים קטנים יש בתמונה ביחס לגדולים, לפי התמרת פורייה.
   בתמונות טבע השיפוע בערך 2-. תמונה "חלקה מדי" יורדת מהר יותר.
7. ביטים לפיקסל (bpp): לא סימן לזיוף! זה מספר לבדיקת הטיה. אם דווקא הוא "מבדיל" בין אמיתי
   למזויף, סימן שהסרטונים שלנו שונים באיכות הדחיסה ולא בזיוף, וצריך להיזהר מהמספרים האחרים.

הבדיקה רק מודדת: היא מחזירה "אין מידע" (None), ו-run_tests.py בודק איזה מספר באמת עובד.
"""
from __future__ import annotations  # כדי ש-"np.ndarray" בחתימות לא יישבר כשאין numpy

import shutil
import subprocess
import time

try:
    import numpy as np
except ImportError:  # בלי numpy הבדיקה לא רצה (למשל בשלב הסיכום ב-GitHub, שלא מתקין חבילות)
    np = None

from . import check_motion as motion  # שימוש חוזר: אותם קטעי זמן, ואותה מדידה של תזוזת המצלמה
from .types import CheckResult, Media

SIZE = motion.SIZE  # 256x256, כמו בחלק 1
BRIGHT, DARK = 250, 5  # מעל 250 = לבן "שרוף", מתחת ל-5 = שחור מלא (מתוך 0 עד 255)
BLOCK = 16  # גודל ריבוע לחיפוש אזורים שטוחים
FLAT_SHARE = 0.25  # רבע הריבועים הכי שטוחים בכל פריים נחשבים "אזור שטוח"
SPECTRUM_BAND = (8, 96)  # אילו תדרים נכנסים לחישוב השיפוע (מחזורים לרוחב התמונה)


def read_rgb(video_path: str, start: float, seconds: float = motion.WINDOW_SECONDS,
             fps: float = motion.FPS) -> np.ndarray:
    """פריימים בצבע מקטע אחד, כמערך בצורה (מספר פריימים, 256, 256, 3), ערכים 0 עד 255."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-i", video_path, "-t", f"{seconds:.2f}",
           "-vf", f"fps={fps:g},scale={SIZE}:{SIZE}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=60).stdout
    size = SIZE * SIZE * 3
    n = len(out) // size
    return np.frombuffer(out[: n * size], dtype=np.uint8).reshape(n, SIZE, SIZE, 3).astype(np.float32)


def to_ycbcr(rgb: np.ndarray):
    """ממיר צבע לבהירות (Y) ושני ערוצי גוון (Cb כחול-צהוב, Cr אדום-ירוק). הנוסחה של BT.601."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def _wobble(series: np.ndarray) -> float:
    """כמה סדרה קופצת סביב הממוצע הנע שלה (5 פריימים). שינוי איטי וחלק לא נחשב.

    הממוצע הנע מוגדר רק באמצע הסדרה (2 פריימים מכל צד חסרים לו), אז משווים רק שם.
    """
    smooth = np.convolve(series, np.ones(5) / 5, mode="valid")
    return float(np.std(series[2:-2] - smooth))


def flicker(y: np.ndarray) -> float:
    """הבהוב בהירות, ביחס לבהירות הממוצעת (בלי יחידות)."""
    means = y.mean(axis=(1, 2))
    return _wobble(means) / (means.mean() + 1.0)


def color_drift(cb: np.ndarray, cr: np.ndarray) -> float:
    """הקפיצות בגוון של כל התמונה (ביחידות צבע)."""
    return float(np.hypot(_wobble(cb.mean(axis=(1, 2))), _wobble(cr.mean(axis=(1, 2)))))


def clip_fractions(rgb: np.ndarray):
    """איזה חלק מהפיקסלים לבן "שרוף", ואיזה חלק שחור מלא."""
    top = rgb.max(axis=-1)
    return float((top >= BRIGHT).mean()), float((top <= DARK).mean())


def chroma_p95(cb: np.ndarray, cr: np.ndarray) -> float:
    """עוצמת הצבע של 5% הפיקסלים הכי צבעוניים (95th percentile של אורך וקטור הגוון)."""
    return float(np.percentile(np.hypot(cb, cr), 95))


def saturation(rgb: np.ndarray) -> float:
    """רוויה ממוצעת: 0 = אפור, 1 = צבע טהור."""
    top, bottom = rgb.max(axis=-1), rgb.min(axis=-1)
    return float(((top - bottom) / (top + 1.0)).mean())


def _block_means(img: np.ndarray, block: int) -> np.ndarray:
    """ממוצע של כל ריבוע block x block בתמונה (תמונה קטנה יותר, בלי הפרטים הקטנים)."""
    n = img.shape[0] // block
    return img.reshape(n, block, n, block).mean(axis=(1, 3))


def flatness_map(img: np.ndarray) -> np.ndarray:
    """כמה כל ריבוע של 16x16 "לא שטוח": השיפוע של התמונה אחרי ממוצע של 4x4 פיקסלים.

    את השיפוע מודדים על תמונה מוקטנת, כדי שרעש קטן (כמו ה"רתיחה" עצמה, או רעש של דחיסה)
    לא יהפוך קיר שטוח ל"לא שטוח".
    """
    small = _block_means(img, 4)
    grad = np.abs(np.diff(small, axis=0, append=small[-1:])) + np.abs(np.diff(small, axis=1, append=small[:, -1:]))
    return _block_means(grad, BLOCK // 4)


def boiling(y: np.ndarray) -> float:
    """כמה האזורים השטוחים "רותחים" אחרי שמיישרים את התמונה לפי תזוזת המצלמה (ביחידות בהירות)."""
    values = []
    for a, b in zip(y[:-1], y[1:]):
        dx, dy = motion.shift_between(a, b)
        # מזיזים את b בחזרה כדי שיעמוד על a (ההזזה נמדדה מ-a ל-b, אז מזיזים בכיוון ההפוך)
        aligned = np.roll(b, (int(round(dy)), int(round(dx))), axis=(0, 1))
        block_diff = _block_means(np.abs(aligned - a), BLOCK)[1:-1, 1:-1]  # בלי השוליים: שם roll "מגלגל" תמונה
        block_grad = flatness_map(a)[1:-1, 1:-1]
        flat = block_grad <= np.quantile(block_grad, FLAT_SHARE)
        values.append(float(np.median(block_diff[flat])))
    return float(np.median(values))


def spectral_slope(y_frame: np.ndarray) -> float:
    """שיפוע הספקטרום: מתאימים קו ישר ל-log(עוצמה) מול log(תדר). בתמונות טבע בערך 2-."""
    win = motion._hanning()
    power = np.abs(np.fft.fftshift(np.fft.fft2((y_frame - y_frame.mean()) * win))) ** 2
    yy, xx = np.indices(power.shape)
    radius = np.hypot(yy - SIZE // 2, xx - SIZE // 2).astype(int)
    radial = np.bincount(radius.ravel(), power.ravel()) / np.maximum(np.bincount(radius.ravel()), 1)
    lo, hi = SPECTRUM_BAND
    freqs = np.arange(lo, hi)
    slope, _ = np.polyfit(np.log(freqs), np.log(radial[lo:hi] + 1e-9), 1)
    return float(slope)


def bits_per_pixel(metadata: dict):
    """כמה ביטים הקובץ "מוציא" על כל פיקסל בכל פריים. לבדיקת הטיה בנתונים, לא סימן לזיוף."""
    try:
        streams = (metadata or {}).get("streams") or []
        video = next(s for s in streams if s.get("codec_type") == "video")
        rate = float(video.get("bit_rate") or (metadata.get("format") or {}).get("bit_rate"))
        fps = _fps(video)
        return round(rate / (float(video["width"]) * float(video["height"]) * fps), 4)
    except (StopIteration, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _fps(video: dict) -> float:
    """קצב הפריימים מתוך ffprobe ('30000/1001' -> 29.97)."""
    top, _, bottom = str(video.get("avg_frame_rate") or "0/1").partition("/")
    return float(top) / float(bottom or 1)


def window_features(rgb: np.ndarray):
    """כל המספרים לקטע אחד, או None אם יש בו מעט מדי פריימים."""
    if len(rgb) < motion.MIN_FRAMES:
        return None
    y, cb, cr = to_ycbcr(rgb)
    bright, dark = clip_fractions(rgb)
    return {
        "flicker": flicker(y),
        "drift": color_drift(cb, cr),
        "bright_clip": bright,
        "dark_clip": dark,
        "chroma_p95": chroma_p95(cb, cr),
        "saturation": saturation(rgb),
        "boiling": boiling(y),
        "spectral_slope": spectral_slope(y[len(y) // 2]),
    }


def check(media: Media) -> CheckResult:
    if np is None:
        return CheckResult("color", None, 0.0, ["בדיקת הצבע לא מותקנת כאן."], error="not installed: numpy")
    if not shutil.which("ffmpeg"):
        return CheckResult("color", None, 0.0, ["בדיקת הצבע לא מותקנת כאן."], error="not installed: ffmpeg")
    start = time.time()
    try:
        # כמו בתנועה: בסרטון איטי (פחות מ-12 פריימים בשנייה) לא מבקשים פריימים כפולים. בלי זה,
        # זוג פריימים זהים נראה כמו קיר שלא "רותח" בכלל (רתיחה 0), כמו אצל AI
        fps = motion.sample_fps(media.metadata)
        windows = []
        for t in motion.window_starts(media.duration):
            # סרטון רגיל: בדיוק אותה קריאה כמו לפני התיקון, אותם מספרים
            rgb = read_rgb(media.video_path, t) if fps == motion.FPS else read_rgb(media.video_path, t, fps=fps)
            features = window_features(rgb)
            if features:
                windows.append(features)
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return CheckResult("color", None, 0.0, ["לא הצלחנו למדוד את הצבעים בסרטון הפעם."],
                           error=f"{type(exc).__name__}: {exc}"[:300])
    if not windows:
        return CheckResult("color", None, 0.0, [motion.too_few_reason(media.metadata, "צבע")],
                           error="too few frames")

    details = {**motion.combine(windows), "bpp": bits_per_pixel(media.metadata),
               "windows": len(windows), "seconds": round(time.time() - start, 2)}
    return CheckResult("color", None, 0.0, ["מדדנו צבע ואור בסרטון (בדיקה ניסיונית, עוד לא משפיעה על התשובה)."],
                       details=details)
