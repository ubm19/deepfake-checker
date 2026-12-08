"""המנוע המתמטי, חלק 5 (ניסיוני): קצב הפריימים. בלי שום מודל, רק numpy ו-ffprobe.

לכל תמונה בסרטון יש "חותמת זמן": מתי היא מוצגת. ההשערה:
- טלפון מצלם בקצב משתנה (VFR): הזמן בין תמונה לתמונה רועד קצת, כי המצלמה מתאימה את עצמה לאור.
  גם "תמונות המפתח" (keyframes, תמונה שלמה שממנה מתחילים לפענח) מונחות לפי מה שקורה בסצנה.
- מחולל AI מקודד את הסרטון בשרת, בקצב קבוע בדיוק, ועם תמונת מפתח כל מספר קבוע של תמונות (GOP).

מודדים ארבעה מספרים:
1. רעד בזמנים (jitter): כמה הזמן בין תמונות קופץ (החציון של המרחקים מהחציון, חלקי החציון).
   0 = קצב קבוע לגמרי.
2. חלק המרווחים החריגים (vfr_share): איזה חלק מהמרווחים רחוק ביותר מ-5% מהמרווח הרגיל.
3. המרווח בין תמונות מפתח (gop_seconds), בשניות (חציון).
4. הפיזור של המרווחים בין תמונות מפתח (gop_spread): סטיית תקן חלקי ממוצע. 0 = קבוע לגמרי.

אזהרה: הרשתות החברתיות מקודדות מחדש כל סרטון שמעלים, ואז גם סרטון מטלפון יוצא בקצב קבוע.
לכן זו רק השערה, שצריך למדוד בכל סבב ובכל פלטפורמה. הבדיקה רק מודדת (fake_score=None).
"""
from __future__ import annotations  # כדי ש-"np.ndarray" בחתימות לא יישבר כשאין numpy

import math
import shutil
import subprocess
import time

try:
    import numpy as np
except ImportError:  # בלי numpy הבדיקה לא רצה (למשל בשלב הסיכום ב-GitHub, שלא מתקין חבילות)
    np = None

from .preprocess import MAX_SECONDS  # רק 90 השניות הראשונות, כמו בשאר הבדיקות
from .types import CheckResult, Media

MIN_PACKETS = 10  # פחות תמונות מזה = אי אפשר למדוד קצב
OFF_SHARE = 0.05  # מרווח שרחוק ביותר מ-5% מהמרווח הרגיל נחשב "חריג"
ROUNDING = 0.0015  # בקבצי WebM/MKV הזמנים מעוגלים למילישנייה. הפרש קטן מזה הוא עיגול, לא רעד


def read_packets(video_path: str) -> str:
    """קריאה אחת של ffprobe: חותמת הזמן וה"דגלים" של כל מנה (packet). בלי לפענח את התמונה, אז זה מהיר."""
    cmd = ["ffprobe", "-v", "error", "-read_intervals", f"%+{MAX_SECONDS}", "-select_streams", "v:0",
           "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", video_path]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout or ""


def parse_packets(text: str):
    """מהפלט של ffprobe לשתי רשימות: חותמות הזמן, והאם כל מנה היא תמונת מפתח.

    שורה רגילה: "0.040000,K__" (K = תמונת מפתח). מדלגים על שורה ריקה, על "N/A", ועל כל שורה
    אחרת שהיא לא מנה. מנה עם D ("discard") לא מוצגת בכלל, אז גם היא לא נספרת.
    """
    pts, is_key = [], []
    for line in text.splitlines():
        fields = line.strip().split(",")
        flags = fields[1].strip() if len(fields) > 1 else ""
        if flags and not all(c.isupper() or c == "_" for c in flags):
            continue  # לא דגלים: שורה של משהו אחר
        try:
            t = float(fields[0])
        except ValueError:
            continue  # שורה ריקה או "N/A"
        if not math.isfinite(t) or "D" in flags:
            continue
        pts.append(t)
        is_key.append("K" in flags)
    return pts, is_key


def _number(x):
    """מספר רגיל (מעוגל), או None. אף פעם לא NaN או אינסוף."""
    return round(float(x), 4) if x is not None and np.isfinite(x) else None


def cadence_numbers(pts: list, is_key: list):
    """כל המספרים, מרשימות של parse_packets. None אם יש פחות מ-MIN_PACKETS תמונות.

    המנות מגיעות בסדר הפענוח, לא בסדר ההצגה, ולכן קודם ממיינים. חותמת כפולה נספרת פעם אחת.
    """
    pts = np.asarray(pts, dtype=float)
    keys = np.asarray(is_key, dtype=bool)
    if len(pts):
        inside = pts < pts.min() + MAX_SECONDS
        pts, keys = pts[inside], keys[inside]
    times = np.unique(pts)  # ממוין, בלי כפולים (ולכן כל מרווח גדול מאפס)
    if len(times) < MIN_PACKETS:
        return None
    gaps = np.diff(times)
    median = float(np.median(gaps))
    off = np.abs(gaps - median)
    key_times = np.unique(pts[keys])
    key_gaps = np.diff(key_times)
    return {
        "jitter": _number(np.median(off) / median),
        "vfr_share": _number((off > max(OFF_SHARE * median, ROUNDING)).mean()),
        # צריך לפחות 2 תמונות מפתח בשביל מרווח אחד, ו-3 בשביל פיזור
        "gop_seconds": _number(np.median(key_gaps)) if len(key_gaps) >= 1 else None,
        "gop_spread": _number(key_gaps.std() / key_gaps.mean()) if len(key_gaps) >= 2 else None,
        # הקשר, לא מספרים להשוואה
        "n_frames": int(len(times)),
        "keyframes": int(len(key_times)),
        "median_interval": round(median, 6),
        "fps_from_packets": _number((len(times) - 1) / (times[-1] - times[0])),  # הקצב הממוצע
    }


def check(media: Media) -> CheckResult:
    if np is None:
        return CheckResult("cadence", None, 0.0, ["בדיקת קצב הפריימים לא מותקנת כאן."],
                           error="not installed: numpy")
    if not shutil.which("ffprobe"):  # ffprobe מגיע יחד עם ffmpeg
        return CheckResult("cadence", None, 0.0, ["בדיקת קצב הפריימים לא מותקנת כאן."],
                           error="not installed: ffmpeg")
    start = time.time()
    try:
        numbers = cadence_numbers(*parse_packets(read_packets(media.video_path)))
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return CheckResult("cadence", None, 0.0, ["לא הצלחנו למדוד את קצב הפריימים בסרטון הפעם."],
                           error=f"{type(exc).__name__}: {exc}"[:300])
    if numbers is None:
        # גם קובץ קול בלי תמונה מגיע לכאן: ffprobe לא מוצא בו אף מנה של תמונה
        return CheckResult("cadence", None, 0.0, ["אין בסרטון מספיק תמונות כדי למדוד את קצב הפריימים."],
                           error="too few frames")
    details = {**numbers, "seconds": round(time.time() - start, 2)}
    return CheckResult("cadence", None, 0.0, ["מדדנו את קצב הפריימים (בדיקה ניסיונית, עוד לא משפיעה על התשובה)."],
                       details=details)
