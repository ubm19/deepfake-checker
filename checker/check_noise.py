"""המנוע המתמטי, חלק 4 (ניסיוני): הרעש של המצלמה. בלי שום מודל, רק numpy.

מצלמה אמיתית היא מכשיר פיזיקלי: החיישן שלה סופר אור, ולכן בכל תמונה יש "רעש" קטן שמציית
לחוקים קבועים של פיזיקה. למחולל AI אין חיישן: הוא מצייר את התמונה. השאלה כאן היא אם לרעש
בסרטון יש את החוקים של מצלמה:

1. כמה רעש יש (noise_level). מודדים בגודל המקורי של התמונה (בלי להקטין, כי הקטנה מוחקת רעש),
   ורק באזורים השטוחים, כדי שפרטים אמיתיים בתמונה לא ייספרו כרעש. ועוד מספר: איזה חלק מהאזור
   השטוח נקי לגמרי מרעש (clean_share). דחיסה חזקה, או מחולל שמצייר "נקי מדי", מוחקים את הרעש.
   את העוצמה, השיפוע (2) והצורה (5) מודדים רק איפה שנשאר רעש.
2. רעש מול בהירות (nlf_slope). בחיישן אמיתי, באזור בהיר יש יותר רעש ("רעש פוטונים":
   השונות של הרעש גדלה עם כמות האור). מודדים את השיפוע של השונות מול הבהירות.
   אצל AI הרעש לא חייב לציית לזה.
3. רעש שנשאר במקום (temporal_corr). רעש של חיישן חדש בכל פריים. מיישרים שני פריימים צמודים
   לפי תזוזת המצלמה, ובודקים כמה הרעש שלהם דומה: 0 = רעש חדש בכל פריים, 1 = אותו רעש בדיוק.
4. רעש "חלק" (spatial_corr). כמה הרעש של פיקסל דומה לרעש של השכן שלו.
5. צורת הרעש (kurtosis). לרעש של חיישן יש התפלגות של פעמון (גאוסיאנית): kurtosis בערך 3.
   מספר גדול יותר = הרבה פיקסלים שקטים ומעט קפיצות חדות.

אזהרה: הדחיסה של הרשתות החברתיות מוחקת ומשנה רעש. לכן את המספרים האלה חייבים לבדוק מול
ביטים-לפיקסל (color_bpp), ולא להסיק כלום לפני המדידה. הבדיקה רק מודדת (fake_score=None),
ו-run_tests.py בודק איזה מספר באמת מבדיל.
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

SIZE = motion.SIZE  # ריבוע של 256x256 מאמצע התמונה, בגודל המקורי (חיתוך, לא הקטנה)
FLAT_SHARE = 0.3  # 30% הריבועים הכי שטוחים בכל פריים הם "אזור שטוח"
FLAT_FLOOR = 2.0  # ריבוע שהממוצע שלו שונה מהשכנים בפחות מזה (מתוך 255) הוא שטוח בכל מקרה
BLOCK = 8  # את השטיחות מודדים על ריבועים של 8x8. בממוצע של 64 פיקסלים הרעש כמעט נעלם,
           # ולכן אזור רועש לא נראה "פחות שטוח" מאזור נקי (אחרת היינו בוחרים דווקא את הנקיים)
BIN_EDGES = (16, 48, 80, 112, 144, 176, 208, 240)  # תחומי בהירות. בלי הכי כהה והכי בהיר (שם הרעש "נחתך")
MIN_BIN_PIXELS = 200  # תחום בהירות עם פחות פיקסלים שטוחים מזה לא נכנס לחישוב השיפוע
MIN_PIXELS = 500  # פחות פיקסלים שטוחים מזה = אי אפשר למדוד


def read_crop(video_path: str, start: float, seconds: float = motion.WINDOW_SECONDS) -> np.ndarray:
    """פריימים באפור מקטע אחד: ריבוע של 256x256 מאמצע התמונה, בלי הקטנה. צורה: (פריימים, 256, 256)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-i", video_path, "-t", f"{seconds:.2f}",
           "-vf", f"fps={motion.FPS},crop={SIZE}:{SIZE},format=gray", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=60).stdout
    n = len(out) // (SIZE * SIZE)
    return np.frombuffer(out[: n * SIZE * SIZE], dtype=np.uint8).reshape(n, SIZE, SIZE).astype(np.float32)


def highpass(y: np.ndarray):
    """מפריד בין "התמונה" ל"רעש": הממוצע של כל ריבוע 3x3 הוא התמונה, ומה שנשאר הוא הרעש.

    מחזיר (רעש, ממוצע מקומי), שניהם בלי שורה ועמודה אחת בכל קצה (שם אין 3x3 שלם).
    """
    h, w = y.shape
    local = sum(y[i:h - 2 + i, j:w - 2 + j] for i in range(3) for j in range(3)) / 9.0
    return y[1:-1, 1:-1] - local, local


def flat_mask(y: np.ndarray) -> np.ndarray:
    """אילו פיקסלים נמצאים באזור שטוח (בגודל של הרעש מ-highpass: בלי שורה ועמודה בכל קצה).

    מחלקים את התמונה לריבועים של 8x8, ומודדים כמה הממוצע של כל ריבוע שונה מהשכנים שלו.
    ריבועים שחורים מדי או בהירים מדי לא נכנסים: פסים שחורים ואור "שרוף" הם בלי רעש בכלל.
    """
    n = y.shape[0] // BLOCK
    means = y[: n * BLOCK, : n * BLOCK].reshape(n, BLOCK, n, BLOCK).mean(axis=(1, 3))
    # השינוי הכי גדול מול אחד מארבעת השכנים (ימין, שמאל, למעלה, למטה). ככה גם ריבוע שצמוד
    # לקצה של משהו (למשל לפס שחור) לא נחשב שטוח: ה-3x3 שלו "רואה" את הקצה
    padded = np.pad(means, 1, mode="edge")
    grad = np.max([np.abs(padded[1:-1, 2:] - means), np.abs(padded[1:-1, :-2] - means),
                   np.abs(padded[2:, 1:-1] - means), np.abs(padded[:-2, 1:-1] - means)], axis=0)
    usable = (means >= BIN_EDGES[0]) & (means < BIN_EDGES[-1])
    if not usable.any():
        return np.zeros((y.shape[0] - 2, y.shape[1] - 2), dtype=bool)
    # הסף: 30% הריבועים הכי שטוחים, אבל לפחות FLAT_FLOOR. בלי הרצפה, תמונה שיש בה קיר נקי לגמרי
    # (שיפוע 0 בדיוק) הייתה בוחרת רק אותו, והרעש בשאר האזורים השטוחים לא היה נמדד בכלל
    flat = usable & (grad <= max(float(np.quantile(grad[usable], FLAT_SHARE)), FLAT_FLOOR))
    full = np.zeros(y.shape, dtype=bool)
    full[: n * BLOCK, : n * BLOCK] = np.repeat(np.repeat(flat, BLOCK, axis=0), BLOCK, axis=1)
    return full[1:-1, 1:-1]


def robust_std(x: np.ndarray) -> float:
    """סטיית תקן "חסינה": לפי החציון של המרחקים מהחציון. כמה פיקסלים חריגים לא משנים אותה."""
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _corr(a: np.ndarray, b: np.ndarray):
    """מתאם (קורלציה) בין שתי רשימות מספרים, או None אם אחת מהן קבועה."""
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return None if denom < 1e-9 else float((a * b).sum() / denom)


def nlf_slope(resid: np.ndarray, local: np.ndarray, mask: np.ndarray):
    """השיפוע של השונות של הרעש מול הבהירות ("noise level function"). None אם יש פחות מ-3 תחומים."""
    means, variances = [], []
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        inside = mask & (local >= lo) & (local < hi)
        if inside.sum() >= MIN_BIN_PIXELS:
            means.append(float(local[inside].mean()))
            variances.append(robust_std(resid[inside]) ** 2)
    if len(means) < 3:
        return None
    slope, _ = np.polyfit(means, variances, 1)
    return float(slope)


def frame_numbers(y: np.ndarray):
    """המספרים של פריים אחד (בלי זה שבין פריימים). None אם אין מספיק אזור שטוח."""
    resid, local = highpass(y)
    mask = flat_mask(y)
    if mask.sum() < MIN_PIXELS:
        return None
    clean = np.abs(resid) < 1e-3  # פיקסל שהרעש בו 0 בדיוק: הדחיסה (או המחולל) מחקו אותו
    clean_share = float(clean[mask].mean())
    noisy = mask & ~clean  # עוצמה, צורה ושיפוע: רק איפה שנשאר רעש, כדי שלא יהיו "חצי נקי, חצי רועש"
    if noisy.sum() < MIN_PIXELS:
        return {"level": 0.0, "clean_share": clean_share, "nlf_slope": None, "spatial_corr": None,
                "kurtosis": None}
    x = resid[noisy]
    level = robust_std(x)
    centered = x - x.mean()
    var = float((centered ** 2).mean())
    # שכנים: ימינה ולמטה, רק כששני הפיקסלים באזור שטוח
    right = mask[:, :-1] & mask[:, 1:]
    down = mask[:-1, :] & mask[1:, :]
    pairs = [_corr(resid[:, :-1][right], resid[:, 1:][right]), _corr(resid[:-1, :][down], resid[1:, :][down])]
    pairs = [p for p in pairs if p is not None]
    return {
        "level": level,
        "clean_share": clean_share,
        "nlf_slope": nlf_slope(resid, local, noisy),
        "spatial_corr": float(np.mean(pairs)) if pairs else None,
        "kurtosis": float((centered ** 4).mean() / var ** 2) if var > 1e-6 else None,
    }


def temporal_corr(a: np.ndarray, b: np.ndarray):
    """כמה הרעש של שני פריימים צמודים דומה, אחרי שמיישרים אותם לפי תזוזת המצלמה."""
    dx, dy = motion.shift_between(a, b)
    # כמו ב-check_color.boiling: מזיזים את b בחזרה כדי שיעמוד על a
    aligned = np.roll(b, (int(round(dy)), int(round(dx))), axis=(0, 1))
    ra, _ = highpass(a)
    rb, _ = highpass(aligned)
    mask = flat_mask(a)
    edge = int(max(abs(dx), abs(dy))) + 2  # בשוליים np.roll "מגלגל" תמונה מהצד השני
    mask[:edge, :] = mask[-edge:, :] = False
    mask[:, :edge] = mask[:, -edge:] = False
    if mask.sum() < MIN_PIXELS:
        return None
    return _corr(ra[mask], rb[mask])


def _median(values: list):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else None


def window_features(frames: np.ndarray):
    """כל המספרים לקטע אחד (החציון על כל הפריימים), או None אם יש בו מעט מדי פריימים."""
    if len(frames) < motion.MIN_FRAMES:
        return None
    per_frame = [n for n in (frame_numbers(f) for f in frames) if n]
    if not per_frame:
        return None
    return {
        "level": _median([n["level"] for n in per_frame]),
        "clean_share": _median([n["clean_share"] for n in per_frame]),
        "nlf_slope": _median([n["nlf_slope"] for n in per_frame]),
        "temporal_corr": _median([temporal_corr(a, b) for a, b in zip(frames[:-1], frames[1:])]),
        "spatial_corr": _median([n["spatial_corr"] for n in per_frame]),
        "kurtosis": _median([n["kurtosis"] for n in per_frame]),
    }


def combine(windows: list) -> dict:
    """החציון של כל מספר על פני הקטעים. מספר שלא נמדד באף קטע לא נכנס."""
    out = {}
    for key in windows[0]:
        value = _median([w[key] for w in windows])
        if value is not None:
            out[key] = round(value, 4)
    return out


def check(media: Media) -> CheckResult:
    if np is None:
        return CheckResult("noise", None, 0.0, ["בדיקת הרעש לא מותקנת כאן."], error="not installed: numpy")
    if not shutil.which("ffmpeg"):
        return CheckResult("noise", None, 0.0, ["בדיקת הרעש לא מותקנת כאן."], error="not installed: ffmpeg")
    start = time.time()
    try:
        windows = []
        for t in motion.window_starts(media.duration):
            features = window_features(read_crop(media.video_path, t))
            if features:
                windows.append(features)
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return CheckResult("noise", None, 0.0, ["לא הצלחנו למדוד את הרעש בסרטון הפעם."],
                           error=f"{type(exc).__name__}: {exc}"[:300])
    if not windows:
        # גם סרטון קטן מ-256x256 מגיע לכאן (אי אפשר לחתוך ממנו ריבוע בגודל הזה)
        return CheckResult("noise", None, 0.0, ["הסרטון קצר או קטן מדי כדי למדוד בו רעש."], error="too few frames")

    details = {**combine(windows), "windows": len(windows), "seconds": round(time.time() - start, 2)}
    return CheckResult("noise", None, 0.0, ["מדדנו את הרעש של המצלמה (בדיקה ניסיונית, עוד לא משפיעה על התשובה)."],
                       details=details)
