"""המנוע המתמטי, חלק 3 (ניסיוני): הקול. בלי שום מודל, רק numpy וקובץ ה-wav (16kHz מונו).

השערות (מהמחקר על קולות מלאכותיים, ראו PR):
1. רעש רקע (noise floor): בחדר אמיתי אף פעם אין שקט מוחלט. קול מלאכותי לפעמים "נקי מדי".
   מודדים כמה החלקים השקטים שקטים, ביחס לחלקים הרועשים (בדציבלים).
2. שקט דיגיטלי (digital silence): כמה מהזמן יש אפס מוחלט. כמעט לא קורה במיקרופון אמיתי.
3. אחידות ההפסקות (pause regularity): בדיבור מלאכותי ההפסקות בין משפטים אחידות מדי.
   מודדים את הפיזור של אורכי ההפסקות (סטיית תקן חלקי ממוצע). קטן = אחיד.
4. יציבות גובה הצליל (pitch jitter): קול אנושי רועד קצת כל הזמן. מוצאים את גובה הצליל בכל
   קטע קטן (אוטוקורלציה: מחפשים אחרי כמה זמן הגל "חוזר על עצמו"), ומודדים כמה הוא קופץ.
5. אנרגיה בתדרים גבוהים (high band): איזה חלק מהאנרגיה מעל 4kHz. חלק מהמחוללים "חותכים" גבוהים.
6. שטיחות הספקטרום (flatness): קרוב ל-1 = רעש, קרוב ל-0 = צליל נקי (דיבור, מוזיקה).

חשוב: הרבה סרטונים ברשתות הם עם מוזיקה ברקע, וזה מבלבל את כל המדדים האלה. לכן כמו חלקים 1 ו-2,
הבדיקה רק מודדת: מחזירה "אין מידע" (None), ו-run_tests.py בודק איזה מספר באמת עובד.
"""
from __future__ import annotations  # כדי ש-"np.ndarray" בחתימות לא יישבר כשאין numpy

import time
import wave

try:
    import numpy as np
except ImportError:  # בלי numpy הבדיקה לא רצה (למשל בשלב הסיכום ב-GitHub)
    np = None

from .types import CheckResult, Media

RATE = 16000  # preprocess.py יוצר wav של 16kHz מונו
FRAME = 320  # 20 מילישניות
QUIET_DB = 25  # מסגרת שקטה ב-25dB מהחלקים הרועשים = "הפסקה"
MIN_PAUSE_FRAMES = 5  # הפסקה של לפחות 100 מילישניות
PITCH_MIN, PITCH_MAX = 70, 400  # טווח גובה הצליל של קול אנושי (Hz)
MIN_SECONDS = 2.0  # פחות מזה אין מה למדוד


def read_wav(path: str) -> np.ndarray:
    """קורא wav של 16 ביט ומחזיר מספרים בין 1- ל-1."""
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("רק wav של 16 ביט")
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        if wav.getnchannels() > 1:
            data = data.reshape(-1, wav.getnchannels()).mean(axis=1)
    return data


def frame_rms(audio: np.ndarray) -> np.ndarray:
    """עוצמה (RMS) של כל מסגרת של 20 מילישניות."""
    n = len(audio) // FRAME
    frames = audio[: n * FRAME].reshape(n, FRAME)
    return np.sqrt((frames ** 2).mean(axis=1))


def noise_floor_db(rms: np.ndarray) -> float:
    """כמה החלקים השקטים (אחוזון 10) חלשים מהרועשים (אחוזון 95), בדציבלים. שלילי; נמוך = שקט יותר."""
    loud = np.percentile(rms, 95) + 1e-9
    quiet = np.percentile(rms, 10) + 1e-9
    return float(20 * np.log10(quiet / loud))


def digital_silence(rms: np.ndarray) -> float:
    """איזה חלק מהמסגרות שקט "דיגיטלי" (כמעט אפס מוחלט)."""
    return float((rms < 1e-4).mean())


def pause_lengths(rms: np.ndarray) -> list:
    """אורכי ההפסקות (במסגרות): רצפים של מסגרות שקטות ב-QUIET_DB מתחת לחלקים הרועשים."""
    loud = np.percentile(rms, 95) + 1e-9
    quiet = 20 * np.log10(rms / loud + 1e-12) < -QUIET_DB
    lengths, run = [], 0
    for q in quiet:
        if q:
            run += 1
        else:
            if run >= MIN_PAUSE_FRAMES:
                lengths.append(run)
            run = 0
    if run >= MIN_PAUSE_FRAMES:
        lengths.append(run)
    return lengths


def pause_regularity(lengths: list):
    """הפיזור של אורכי ההפסקות (סטיית תקן חלקי ממוצע). None אם יש פחות מ-3 הפסקות."""
    if len(lengths) < 3:
        return None
    lengths = np.array(lengths, dtype=float)
    return float(lengths.std() / lengths.mean())


def pitch_track(audio: np.ndarray, rate: int = RATE) -> np.ndarray:
    """גובה הצליל (Hz) בכל מסגרת של 40 מילישניות שיש בה צליל ברור (אחרת היא לא נכנסת).

    אוטוקורלציה: משווים את הגל לעצמו מוזז, ומוצאים את ההזזה שבה הוא הכי דומה לעצמו.
    ההזזה הזו היא אורך מחזור אחד, והתדר הוא 1 חלקי האורך.
    """
    size = int(0.04 * rate)
    lo, hi = int(rate / PITCH_MAX), int(rate / PITCH_MIN)
    pitches = []
    for start in range(0, len(audio) - size, size // 2):
        frame = audio[start:start + size]
        frame = frame - frame.mean()
        energy = float((frame ** 2).sum())
        if energy < 1e-4:
            continue
        corr = np.correlate(frame, frame, mode="full")[size - 1:] / energy
        lag = lo + int(np.argmax(corr[lo:hi]))
        if corr[lag] > 0.5:  # רק כשהגל באמת חוזר על עצמו (צליל קולי, לא רעש)
            pitches.append(rate / lag)
    return np.array(pitches)


def pitch_jitter(pitches: np.ndarray):
    """כמה גובה הצליל קופץ ממסגרת למסגרת, ביחס לגובה הממוצע. None אם אין מספיק מסגרות קוליות."""
    if len(pitches) < 10:
        return None
    jumps = np.abs(np.diff(pitches))
    jumps = jumps[jumps < 0.2 * pitches.mean()]  # קפיצה גדולה = מילה חדשה או טעות, לא רעד
    if len(jumps) < 5:
        return None
    return float(jumps.mean() / pitches.mean())


def spectrum_numbers(audio: np.ndarray, rate: int = RATE):
    """(חלק האנרגיה מעל 4kHz, שטיחות הספקטרום הממוצעת) על פני מסגרות של 64 מילישניות.

    קול שקט לגמרי (שקט דיגיטלי, למשל סרטון שהקול שלו הושתק) = (None, None): אין צליל למדוד.
    """
    size = 1024
    n = len(audio) // size
    frames = audio[: n * size].reshape(n, size) * np.hanning(size)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    if not power.any():  # בלי זה יצא NaN (0 חלקי 0), ו-NaN מקלקל את ה-AUC ב-run_tests.py
        return None, None
    power += 1e-12
    freqs = np.fft.rfftfreq(size, 1 / rate)
    total = power.sum(axis=1)
    loud = total > np.percentile(total, 50)  # רק המסגרות הרועשות יותר
    if not loud.any():
        # צליל קבוע לגמרי (למשל צפצוף של 1000Hz): רוב המסגרות באותה עוצמה בדיוק, ואף אחת לא
        # "מעל החציון". אז החישוב היה 0 חלקי 0 (NaN). במקרה כזה לוקחים גם את המסגרות שבחציון
        loud = total >= np.percentile(total, 50)
    high = float(power[loud][:, freqs >= 4000].sum() / power[loud].sum())
    flatness = np.exp(np.log(power[loud]).mean(axis=1)) / power[loud].mean(axis=1)
    return high, float(np.median(flatness))


def measure(audio: np.ndarray) -> dict:
    """כל המספרים לקובץ קול אחד."""
    rms = frame_rms(audio)
    high, flatness = spectrum_numbers(audio)
    return {
        "noise_floor": round(noise_floor_db(rms), 2),
        "digital_silence": round(digital_silence(rms), 4),
        "pause_regularity": pause_regularity(pause_lengths(rms)),
        "pitch_jitter": pitch_jitter(pitch_track(audio)),
        "high_band": None if high is None else round(high, 4),  # None = שקט דיגיטלי מלא
        "flatness": None if flatness is None else round(flatness, 4),
    }


def check(media: Media) -> CheckResult:
    if np is None:
        return CheckResult("voice", None, 0.0, ["בדיקת הקול לא מותקנת כאן."], error="not installed: numpy")
    if not media.audio_path:
        return CheckResult("voice", None, 0.0, ["אין קול בסרטון."], error="no audio")
    start = time.time()
    try:
        audio = read_wav(media.audio_path)
        if len(audio) < MIN_SECONDS * RATE:
            return CheckResult("voice", None, 0.0, ["הקול קצר מדי כדי למדוד אותו."], error="too short")
        numbers = measure(audio)
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return CheckResult("voice", None, 0.0, ["לא הצלחנו למדוד את הקול הפעם."],
                           error=f"{type(exc).__name__}: {exc}"[:300])
    numbers = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in numbers.items()}
    details = {**numbers, "seconds": round(time.time() - start, 2)}
    return CheckResult("voice", None, 0.0, ["מדדנו את הקול בסרטון (בדיקה ניסיונית, עוד לא משפיעה על התשובה)."],
                       details=details)
