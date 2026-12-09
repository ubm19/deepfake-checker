"""מריץ את האפליקציה על כל הסרטונים ברשימת הבדיקה ומודד כמה היא צודקת.

לא צריך להוריד סרטונים: ב-tests/labels.csv כותבים קישור לכל סרטון (עמודה url)
ואת התשובה הנכונה (עמודה expected). הסקריפט מוריד, בודק ומוחק כל סרטון בעצמו.
אפשר גם לשים קובץ ב-tests/videos/ ולכתוב את השם שלו בעמודה file.

להרצה:  python run_tests.py
הרצה של חלק מהרשימה (למשל בכמה מחשבים במקביל):  SHARD=2/4 python run_tests.py
הגלאים המקומיים (checker/detectors) רצים אוטומטית אם החבילות שלהם מותקנות, ובסוף
מודפסת השוואה ביניהם: כמה זיופים כל גלאי תופס, וכמה סרטונים אמיתיים הוא מסמן בטעות.
התוצאות נשמרות ב-results.csv ומודפסות למסך, כולל הציון של כל אחת מחמש הבדיקות,
כדי שאפשר יהיה לראות למה כל סרטון קיבל את הצבע שלו.
"""
import csv
import os
import sys
import time
from collections import defaultdict

from checker import detectors
from checker.fetch import FetchError
from checker.pipeline import AFTER, AFTER_EXPERIMENTAL, EXPERIMENTAL, HEAVY, analyze, analyze_url

LABELS = os.path.join("tests", "labels.csv")
VIDEOS = os.path.join("tests", "videos")
OUT = "results.csv"

FAKE = "מזויף"
RED = "אדום"

# הבדיקות, לפי הסדר שבו הן מודפסות ונשמרות בטבלה: חמש הקבועות ואז הגלאים המקומיים (ניסיוניים)
CHECK_NAMES = {"signature": "חתימה", "source": "מקור", "image": "תמונה",
               "audio": "קול", "content": "תוכן", "detectra": "Detectra", "smaug": "Smaug",
               "watermark": "סימן מים", "tropa": "קול Tropa", "voiceguard": "קול VoiceGuard",
               "fingerprint": "טביעת אצבע", "motion": "תנועה", "color": "צבע",
               "brain": "המוח", "brain_small": "המוח הקטן", "brain_clean": "מדד הניקיון", "voice": "קול מתמטי", "noise": "רעש מצלמה",
               "cadence": "קצב פריימים", "avsync": "קול מול תמונה", "codec": "פרטי הקידוד"}

# הגלאים שמשווים ביניהם בסוף ההרצה (Sightengine וגם הגלאים המקומיים)
# המוחות (brain, brain_small, brain_clean) כוילו על הסבבים הקודמים, אז רק על סבב חדש ההשוואה שלהם הוגנת.
DETECTOR_NAMES = ("image", "detectra", "smaug", "watermark", "tropa", "voiceguard", "fingerprint",
                  "brain", "brain_small", "brain_clean")

# בדיקות של "נמצא / לא נמצא": אם לא נמצא כלום אין ציון (אין מידע), אבל בהשוואה זה נספר "לא נתפס"
PRESENCE_CHECKS = ("watermark", "fingerprint")

# המספרים הגולמיים של המנוע המתמטי (checker/check_motion.py). לכל אחד בודקים בסוף ההרצה
# אם הוא מבדיל בין אמיתי למזויף (AUC), עוד לפני שבונים ממנו ציון.
FEATURES = {
    # טביעת האצבע של הקובץ: מועמד חדש לרמז, נמדד בלבד (checker/check_fingerprint.py)
    "fingerprint_grid_aspect": "יחס צד של מחולל (20:11)",
    # חלק 1: תנועה (checker/check_motion.py)
    "motion_jitter": "רעידות מצלמה", "motion_volatility": "תנודתיות השינוי",
    "motion_coherence": "דמיון יתר", "motion_volatility_small": "תנודתיות בתמונה קטנה",
    # חלק 2: צבע ואור (checker/check_color.py)
    "color_flicker": "הבהוב בהירות", "color_drift": "נדידת צבע",
    "color_bright_clip": "פיקסלים שרופים", "color_dark_clip": "פיקסלים שחורים",
    "color_chroma_p95": "עוצמת צבע", "color_saturation": "רוויה",
    "color_boiling": "רתיחה באזורים שטוחים", "color_spectral_slope": "שיפוע הספקטרום",
    # לא סימן לזיוף: אם דווקא הוא מבדיל, יש הטיה בסרטונים שלנו (איכות דחיסה שונה)
    "color_bpp": "ביטים לפיקסל (בדיקת הטיה)",
    # חלק 3: קול (checker/check_voice.py)
    "voice_noise_floor": "רעש רקע (dB)", "voice_digital_silence": "שקט דיגיטלי",
    "voice_pause_regularity": "פיזור ההפסקות", "voice_pitch_jitter": "רעד בגובה הקול",
    "voice_high_band": "אנרגיה מעל 4kHz", "voice_flatness": "שטיחות הספקטרום של הקול",
    # חלק 3ב: קול מול תמונה (checker/check_avsync.py)
    "avsync_corr0": "קול ותמונה יחד (בלי השהיה)", "avsync_peak": "קול ותמונה: ההתאמה הכי טובה",
    "avsync_lag": "קול ותמונה: השהיה (שניות)", "avsync_sharpness": "קול ותמונה: חדות ההתאמה",
    # לא סימן לזיוף: בסרטון קצר ה"שיא" גבוה יותר גם במקרה. אם זה מבדיל, ההתאמה אולי מודדת רק אורך
    "avsync_samples": "קול ותמונה: מספר מדידות (בדיקת הטיה)",
    # חלק 4: הרעש של המצלמה (checker/check_noise.py)
    "noise_level": "עוצמת הרעש", "noise_clean_share": "אזור נקי מרעש", "noise_nlf_slope": "רעש מול בהירות",
    "noise_temporal_corr": "רעש שנשאר במקום", "noise_spatial_corr": "רעש חלק",
    "noise_kurtosis": "צורת הרעש",
    # חלק 5: קצב הפריימים (checker/check_cadence.py)
    "cadence_jitter": "רעד בזמני הפריימים", "cadence_vfr_share": "מרווחים חריגים בין פריימים",
    "cadence_gop_seconds": "מרווח בין תמונות מפתח (שניות)", "cadence_gop_spread": "פיזור תמונות המפתח",
    # חלק 6: פרטי הקידוד (checker/check_codec.py)
    # לקרוא לפי פלטפורמה: כשרשת חברתית מקודדת את הסרטון מחדש, רוב הפרטים האלה נמחקים או מתחלפים
    "codec_color_tagged": "תגיות צבע בקובץ", "codec_hdr": "HDR", "codec_full_range": "טווח צבע מלא",
    "codec_bframes": "תמונות B", "codec_audio_rate_khz": "קצב דגימת הקול (kHz)", "codec_audio_channels": "ערוצי קול",
}
# הבדיקות שהמספרים שלהן מוצגים מתחת לשורה של כל סרטון (שורה לכל בדיקה)
FEATURE_CHECKS = ("motion", "color", "voice", "noise", "cadence", "avsync", "codec")

# תגיות שיש כמעט בכל קובץ mp4 ולא מלמדות כלום. לא שומרים אותן בטבלה, כדי שיהיה מקום לחשובות.
BORING_TAGS = ("major_brand", "minor_version", "compatible_brands", "language", "vendor_id")

# שגיאות שהן מצב קבוע ולא תקלה (בדיקה שעוד לא נבנתה, גלאי שלא מותקן). לא מדפיסים אותן בכל שורה.
KNOWN_ERRORS = ("not implemented", "not installed")

# כאן נשמרים הציונים של Sightengine לכל תמונה (רק מספרים), כדי שהרצה חוזרת על אותם
# סרטונים לא תבזבז את המכסה החינמית. ראו checker/check_image.py.
DEFAULT_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "deepfake-checker",
                             "sightengine.json")


def keys_warning():
    """מחזיר אזהרה אם המפתחות של Sightengine לא נטענו, אחרת None."""
    if os.getenv("SIGHTENGINE_API_USER") and os.getenv("SIGHTENGINE_API_SECRET"):
        return None
    return ("⚠️  המפתחות של Sightengine לא נטענו, אז בדיקת התמונה לא תרוץ והכול ייצא צהוב.\n"
            "   ב-Colab: מריצים את תא 2 (המפתחות) ואז שוב את התא הזה.")


def score_columns(results) -> dict:
    """הופך את התוצאות של חמש הבדיקות לעמודות בטבלה.

    לכל בדיקה עמודה score_<שם>: הציון באחוזים (0 = נראה אמיתי, 100 = נראה מזויף),
    או ריק אם לא היה לה מידע. (הקידומת score_ כדי לא לדרוס עמודות של labels.csv, כמו source.)
    image_frames: הציון של כל תמונה שגלאי ה-AI בדק. patterns: דפוסי ההונאה שנמצאו בדיבור.
    results=None (הסרטון לא נבדק) מחזיר את אותן עמודות, ריקות.
    """
    results = results or {}
    cols = {}
    for name in CHECK_NAMES:
        score = getattr(results.get(name), "fake_score", None)
        cols[f"score_{name}"] = "" if score is None else round(score * 100)
    for name in DETECTOR_NAMES:  # הציון של כל תמונה, ולגלאים המקומיים גם כמה שניות לקח
        details = getattr(results.get(name), "details", None) or {}
        cols[f"{name}_frames"] = " ".join(str(round(s * 100)) for s in details.get("frame_scores", []))
        if name != "image":
            cols[f"{name}_seconds"] = details.get("seconds", "")
    for name in PRESENCE_CHECKS:  # האם הבדיקה רצה בלי שגיאה (גם אם לא מצאה כלום)
        res = results.get(name)
        cols[f"{name}_ran"] = "1" if res is not None and res.error is None else ""
    marks = (getattr(results.get("watermark"), "details", None) or {}).get("marks") or {}
    cols["watermark_marks"] = " ".join(f"{name}:{n}" for name, n in marks.items())  # כלי:מספר תמונות
    # טביעת האצבע של הקובץ: המספרים הגולמיים, כדי שאפשר יהיה לחפש בהם דפוסים חדשים אחר כך
    facts = getattr(results.get("fingerprint"), "details", None) or {}
    cols["fingerprint_info"] = fingerprint_info(facts)
    cols["fingerprint_hints"] = " ".join(facts.get("hints") or [])
    tags = {k: v for k, v in (facts.get("tags") or {}).items() if not k.endswith(BORING_TAGS)}
    cols["fingerprint_tags"] = "; ".join(f"{k}={v}" for k, v in tags.items())[:500]
    for column in FEATURES:  # "color_bright_clip" -> results["color"].details["bright_clip"]
        check, key = column.split("_", 1)
        value = (getattr(results.get(check), "details", None) or {}).get(key)
        cols[column] = "" if value is None else value
    # תווית ה-AI של טיקטוק (checker/tiktok_label.py), אם הפוסט מסומן
    flags = (getattr(results.get("source"), "details", None) or {}).get("platform_ai_flags") or {}
    cols["platform_ai_flags"] = " ".join(f"{k}={v}" for k, v in flags.items())
    # כמה שניות לקחה כל בדיקה (pipeline._safe), למשל "content:12.3 smaug:8.1". בשביל משימה 6: מהירות
    cols["timings"] = " ".join(f"{name}:{res.details['run_seconds']}" for name, res in results.items()
                               if isinstance(getattr(res, "details", None), dict)
                               and "run_seconds" in res.details)
    content_details = getattr(results.get("content"), "details", None) or {}
    patterns = content_details.get("patterns") or {}
    cols["patterns"] = "; ".join(f"{group}: {', '.join(words)}" for group, words in patterns.items())
    # למה בדיקה לא נתנה ציון (למשל: חסרים מפתחות, נגמרה המכסה, התמלול נכשל)
    errors = []
    for name, label in CHECK_NAMES.items():
        error = getattr(results.get(name), "error", None)
        if error and not any(known in error for known in KNOWN_ERRORS):
            errors.append(f"{label}: {error[:120]}")
    cols["errors"] = "; ".join(errors)
    return cols


def fingerprint_info(facts: dict) -> str:
    """שורה קצרה מהמספרים של טביעת האצבע, למשל "8.02s 24fps 720x1280 h264 audio". ריק אם אין."""
    if not facts:
        return ""
    parts = []
    if facts.get("duration"):
        parts.append(f"{facts['duration']}s")
    if facts.get("fps"):
        parts.append(f"{facts['fps']:g}fps")
    if facts.get("width") and facts.get("height"):
        parts.append(f"{facts['width']}x{facts['height']}")
    if facts.get("codec"):
        parts.append(str(facts["codec"]))
    parts.append("audio" if facts.get("has_audio") else "no-audio")
    return " ".join(parts)


def scores_line(cols: dict) -> str:
    """שורה קצרה למסך, למשל: "חתימה - | מקור - | תמונה 12% (5 8 12 30) | קול - | תוכן 10%".

    המספרים של המנוע המתמטי (FEATURE_CHECKS) מודפסים מתחתיה, שורה לכל בדיקה, למשל
    "   תנועה: רעידות מצלמה 0.42 | דמיון יתר 0.99". אחרת השורה הייתה ארוכה מכדי לקרוא אותה.
    """
    parts, numbers = [], []
    for name, label in CHECK_NAMES.items():
        value = cols.get(f"score_{name}", "")
        text = f"{label} -" if value == "" else f"{label} {value}%"
        if cols.get(f"{name}_frames"):
            text += f" ({cols[f'{name}_frames']})"
        if name == "watermark" and cols.get("watermark_marks"):
            text += f" ({cols['watermark_marks']})"
        if name == "source" and cols.get("platform_ai_flags"):
            text += f" (תווית AI של טיקטוק: {cols['platform_ai_flags']})"
        if name == "fingerprint" and cols.get("fingerprint_info"):
            text += f" ({cols['fingerprint_info']})"
        if name in FEATURE_CHECKS:
            mine = [(c, label) for c, label in FEATURES.items() if c.startswith(name + "_") and cols.get(c) != ""]
            if mine:
                numbers.append(f"   {label}: " + " | ".join(f"{what} {cols[c]}" for c, what in mine))
                if value == "":
                    continue  # אין ציון: השם כבר מופיע בשורה של המספרים
        parts.append(text)
    line = " | ".join(parts)
    if numbers:
        line += "\n" + "\n".join(numbers)
    if cols.get("patterns"):
        line += f"\n   דפוסי הונאה: {cols['patterns']}"
    if cols.get("errors"):
        line += f"\n   ✗ בדיקה שנכשלה: {cols['errors']}"
    return line


def shard(rows: list, spec: str) -> list:
    """SHARD="2/4": מחזיר את החלק השני מתוך ארבעה (שורות 2, 6, 10, ...). ריק = כל השורות."""
    if not spec:
        return rows
    k, n = (int(x) for x in spec.split("/"))
    return rows[k - 1::n]


def _auc(fakes: list, reals: list):
    """הסיכוי שזיוף אקראי יקבל ציון גבוה יותר מסרטון אמיתי אקראי. 1 = מושלם, 0.5 = ניחוש."""
    if not fakes or not reals:
        return None
    wins = sum(1.0 if f > r else 0.5 if f == r else 0.0 for f in fakes for r in reals)
    return wins / (len(fakes) * len(reals))


def compare_detectors(out_rows: list, thresholds=(50, 65, 80, 90)) -> list:
    """שורות טקסט שמשוות בין הגלאים: בכל סף, כמה זיופים נתפסו וכמה אמיתיים סומנו בטעות."""
    lines = []
    for name in DETECTOR_NAMES:
        fakes, reals = [], []
        for row in out_rows:
            value = row.get(f"score_{name}", "")
            if value == "" and name in PRESENCE_CHECKS and str(row.get(f"{name}_ran", "")) == "1":
                value = 0  # הבדיקה רצה ולא מצאה כלום: בהשוואה זה "לא נתפס"
            if value == "":
                continue
            (fakes if (row.get("expected") or "").strip() == FAKE else reals).append(value)
        if not fakes and not reals:
            continue
        auc = _auc(fakes, reals)
        auc_text = "-" if auc is None else f"{auc:.2f}"
        lines.append(f"{CHECK_NAMES[name]}: {len(fakes)} זיופים, {len(reals)} אמיתיים, AUC {auc_text}")
        for t in thresholds:
            caught = sum(v >= t for v in fakes)
            false = sum(v >= t for v in reals)
            lines.append(f"   מעל {t}%: תפס {caught} מתוך {len(fakes)} זיופים | "
                         f"סימן בטעות {false} מתוך {len(reals)} אמיתיים")
    return lines


# בדיקת יציבות: מספר "מחזיק" רק אם בכל סבב בדיקה (עמודה round ב-labels.csv) הוא באותו צד,
# ולפחות 0.05 רחוק מניחוש (AUC 0.5). סבב עם פחות מ-5 זיופים או 5 אמיתיים לא נספר.
MIN_PER_ROUND = 5
STABLE_MARGIN = 0.05


def _split(rows: list, column: str):
    """הערכים של עמודה, מחולקים לזיופים ולאמיתיים (שורות בלי ערך מדלגים)."""
    fakes, reals = [], []
    for row in rows:
        try:
            value = float(row.get(column, ""))
        except (TypeError, ValueError):
            continue
        (fakes if (row.get("expected") or "").strip() == FAKE else reals).append(value)
    return fakes, reals


def _round_of(row) -> str:
    return str(row.get("round") or "").strip()


def per_round_auc(out_rows: list, column: str) -> list:
    """[(סבב, AUC או None)] לכל סבב בדיקה, לפי הסדר."""
    rounds = sorted({_round_of(r) for r in out_rows} - {""}, key=lambda k: (len(k), k))
    result = []
    for k in rounds:
        fakes, reals = _split([r for r in out_rows if _round_of(r) == k], column)
        enough = len(fakes) >= MIN_PER_ROUND and len(reals) >= MIN_PER_ROUND
        result.append((k, _auc(fakes, reals) if enough else None))
    return result


def holds_in_every_round(per_round: list) -> bool:
    """True אם המספר נמדד בכל הסבבים (לפחות 2), ובכולם הוא באותו צד ורחוק מספיק מניחוש."""
    values = [a for _k, a in per_round]
    if len(values) < 2 or any(a is None for a in values):
        return False
    return all(a >= 0.5 + STABLE_MARGIN for a in values) or all(a <= 0.5 - STABLE_MARGIN for a in values)


def compare_features(out_rows: list) -> list:
    """לכל מספר גולמי של המנוע המתמטי: האם הוא גבוה יותר בזיופים או באמיתיים, וכמה חזק (AUC).

    AUC 0.5 = לא מבדיל בכלל. ככל שהוא רחוק יותר מ-0.5 (למעלה או למטה), המספר מבדיל טוב יותר.
    אם יש כמה סבבי בדיקה, מודפס גם ה-AUC בכל סבב לבד: מספר שמבדיל רק בסבב אחד הוא כנראה מקרה.
    """
    lines, stable = [], []
    for column, label in FEATURES.items():
        fakes, reals = _split(out_rows, column)
        auc = _auc(fakes, reals)
        if auc is None:
            continue
        side = "גבוה יותר בזיופים" if auc >= 0.5 else "נמוך יותר בזיופים"
        lines.append(f"{label}: AUC {auc:.2f} ({side}, כוח הבחנה {abs(auc - 0.5) * 2:.2f}) | "
                     f"חציון בזיופים {sorted(fakes)[len(fakes) // 2]:g}, באמיתיים {sorted(reals)[len(reals) // 2]:g}")
        per_round = per_round_auc(out_rows, column)
        if len(per_round) > 1:
            text = " | ".join(f"סבב {k}: {'-' if a is None else f'{a:.2f}'}" for k, a in per_round)
            mark = "  ✓ מחזיק בכל הסבבים" if holds_in_every_round(per_round) else ""
            lines.append(f"   לפי סבב: {text}{mark}")
            if mark:
                stable.append(label)
    if lines and any(line.startswith("   לפי סבב") for line in lines):
        lines.append("מחזיקים בכל הסבבים: " + (", ".join(stable) if stable else "אף אחד"))
    return lines


def _median(values: list) -> float:
    values = sorted(values)
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def compare_timings(out_rows: list) -> list:
    """שורות טקסט: כמה זמן לקחה כל בדיקה (חציון וממוצע בשניות), מהאיטית למהירה.

    הבדיקות הקלות רצות במקביל, והכבדות (pipeline.HEAVY) אחת אחרי השנייה. לכן הזמן של סרטון שלם
    הוא בערך: הורדה + הכנה + (הכבדות יחד, או הקלה הכי איטית אם היא ארוכה יותר) + המוח.
    "הורדה והכנה (בערך)" = הזמן של כל הסרטון פחות כל אלה.
    """
    per_check = defaultdict(list)
    totals, overhead = [], []
    for row in out_rows:
        timings = {}
        for item in str(row.get("timings") or "").split():
            name, _, value = item.partition(":")
            try:
                timings[name] = float(value)
            except ValueError:
                continue
        if not timings:
            continue
        for name, value in timings.items():
            per_check[name].append(value)
        try:
            total = float(row.get("seconds") or "")
        except ValueError:
            continue
        totals.append(total)
        heavy = sum(v for n, v in timings.items() if n in HEAVY)
        summaries = set(AFTER) | set(AFTER_EXPERIMENTAL)  # הבדיקות המסכמות רצות אחרי כל השאר
        light = max((v for n, v in timings.items() if n not in HEAVY and n not in summaries), default=0.0)
        after = sum(v for n, v in timings.items() if n in summaries)
        overhead.append(max(0.0, total - max(heavy, light) - after))
    if not totals:
        return []
    lines = [f"סרטון שלם: חציון {_median(totals):.1f} שניות, ממוצע {sum(totals) / len(totals):.1f} "
             f"(מתוך {len(totals)} סרטונים)",
             f"הורדה והכנה (בערך): חציון {_median(overhead):.1f} שניות"]
    order = sorted(per_check, key=lambda n: -_median(per_check[n]))
    for name in order:
        values = per_check[name]
        label = CHECK_NAMES.get(name, name)
        lines.append(f"   {label}: חציון {_median(values):.1f} שניות, ממוצע {sum(values) / len(values):.1f}, "
                     f"הכי איטי {max(values):.1f}")
    return lines


def load_results(paths: list) -> list:
    """קורא כמה קבצי results.csv (למשל מכמה חלקים שרצו במקביל) לרשימה אחת, עם ציונים כמספרים."""
    rows = []
    for path in paths:
        with open(path, encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                for key, value in row.items():
                    if key.startswith("score_") and value not in ("", None):
                        row[key] = float(value)
                rows.append(row)
    return rows


def summary(paths: list) -> None:
    """python run_tests.py --summary a.csv b.csv ...: השוואת גלאים על כל הקבצים יחד."""
    rows = load_results(paths)
    checked = [r for r in rows if r.get("result")]
    print(f"{len(checked)} סרטונים נבדקו, {len(rows) - len(checked)} לא נבדקו (הורדה נכשלה).")
    print("\n=== השוואת גלאים (בלי השופט: רק הציון של כל גלאי לבד) ===")
    print("\n".join(compare_detectors(rows)))
    features = compare_features(rows)
    if features:
        print("\n=== המנוע המתמטי: איזה מספר מבדיל בין אמיתי למזויף ===")
        print("\n".join(features))
    timings = compare_timings(rows)
    if timings:
        print("\n=== מהירות: כמה זמן לקחה כל בדיקה ===")
        print("\n".join(timings))


def check_row(row):
    """מחזיר (צבע או None, הודעה, תוצאות הבדיקות או None)."""
    file_name = (row.get("file") or "").strip()
    url = (row.get("url") or "").strip()
    path = os.path.join(VIDEOS, file_name) if file_name else ""
    try:
        if path and os.path.exists(path):
            verdict, results = analyze(path)
        elif url:
            verdict, results = analyze_url(url)
        else:
            return None, "אין קישור ואין קובץ", None
        return verdict.color, verdict.headline, results
    except FetchError as exc:
        return None, f"הורדה נכשלה: {exc}", None
    except Exception as exc:
        return None, f"שגיאה: {exc}", None


def main():
    if not os.path.exists(LABELS):
        sys.exit(f"לא מצאתי את {LABELS}")

    with open(LABELS, encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh)
                if (r.get("url") or "").strip() or (r.get("file") or "").strip()]
    rows = shard(rows, os.getenv("SHARD", ""))

    out_rows = []
    by_type = defaultdict(lambda: {"total": 0, "caught": 0})
    real_total = real_false_alarm = 0
    fake_total = fake_caught = 0
    skipped = 0
    os.environ.setdefault("SIGHTENGINE_CACHE", DEFAULT_CACHE)  # חוסך במכסה בהרצות חוזרות
    warning = keys_warning()
    if warning:
        print(warning + "\n")
    # הגלאים המקומיים רצים אם החבילות שלהם מותקנות (השופט לא רואה אותם, רק המדידה)
    # כל הבדיקות הניסיוניות. מה שלא מותקן מחזיר "not installed" ולא מודפס בכל שורה.
    # (כולל המוח. שימו לב: הוא אומן על הסרטונים האלה עצמם, אז הציון שלו כאן אופטימי מדי.
    # הציון ההוגן שלו מודפס ב-train_brain.py, בשיטת "השאר-אחד-בחוץ".)
    os.environ.setdefault("EXPERIMENTAL_CHECKS", ",".join(list(EXPERIMENTAL) + list(AFTER_EXPERIMENTAL)))
    for name in detectors.DETECTORS:
        missing = detectors.missing_packages(name)
        status = "פעיל" if not missing else "לא מותקן (חסר: " + ", ".join(missing) + ")"
        print(f"גלאי מקומי {CHECK_NAMES[name]}: {status}")
    print()
    print("בשורת הציונים: 0% = נראה אמיתי, 100% = נראה מזויף, - = אין מידע.\n")

    for i, row in enumerate(rows, 1):
        expected = (row.get("expected") or "").strip()
        name = (row.get("file") or row.get("url") or "").strip()
        start = time.time()
        color, message, results = check_row(row)
        seconds = round(time.time() - start, 1)
        cols = score_columns(results)

        if color is None:
            skipped += 1
            print(f"{i}. ⚠️  {name}\n   {message}")
        else:
            print(f"{i}. ציפינו ל: {expected} | קיבלנו: {color} ({seconds} שניות)\n   {name}")
            print(f"   {scores_line(cols)}")
            if expected == FAKE:
                fake_total += 1
                caught = color == RED
                fake_caught += caught
                kind = (row.get("danger_type") or "").strip() or "לא צוין"
                by_type[kind]["total"] += 1
                by_type[kind]["caught"] += caught
            else:
                real_total += 1
                real_false_alarm += color == RED

        out_rows.append({**row, "result": color or "", "message": message, "seconds": seconds,
                         **cols})

    if out_rows:
        with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
            writer.writeheader()
            writer.writerows(out_rows)

    print("\n=== סיכום ===")
    print(f"נבדקו {len(rows) - skipped} סרטונים, {skipped} לא נבדקו (ראו ⚠️ למעלה).")
    if real_total:
        print(f"אזעקות שווא (סרטון אמיתי שסומן אדום): {real_false_alarm} מתוך {real_total}"
              "  ← המספר הכי חשוב, צריך להיות קרוב ל-0")
    else:
        print("אין עדיין סרטונים אמיתיים ברשימה, אז אי אפשר למדוד אזעקות שווא. כדאי להוסיף.")
    if fake_total:
        print(f"זיופים שנתפסו (אדום): {fake_caught} מתוך {fake_total}")
        for kind, s in sorted(by_type.items()):
            print(f"   {kind}: {s['caught']} מתוך {s['total']}")
    comparison = compare_detectors(out_rows)
    if comparison:
        print("\n=== השוואת גלאים (בלי השופט: רק הציון של כל גלאי לבד) ===")
        print("\n".join(comparison))
    features = compare_features(out_rows)
    if features:
        print("\n=== המנוע המתמטי: איזה מספר מבדיל בין אמיתי למזויף ===")
        print("\n".join(features))
    timings = compare_timings(out_rows)
    if timings:
        print("\n=== מהירות: כמה זמן לקחה כל בדיקה ===")
        print("\n".join(timings))
    print(f"התוצאות המלאות נשמרו ב-{OUT}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--summary":
        summary(sys.argv[2:])
    else:
        main()
