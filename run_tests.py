"""מריץ את האפליקציה על כל הסרטונים ברשימת הבדיקה ומודד כמה היא צודקת.

לא צריך להוריד סרטונים: ב-tests/labels.csv כותבים קישור לכל סרטון (עמודה url)
ואת התשובה הנכונה (עמודה expected). הסקריפט מוריד, בודק ומוחק כל סרטון בעצמו.
אפשר גם לשים קובץ ב-tests/videos/ ולכתוב את השם שלו בעמודה file.

להרצה:  python run_tests.py
התוצאות נשמרות ב-results.csv ומודפסות למסך, כולל הציון של כל אחת מחמש הבדיקות,
כדי שאפשר יהיה לראות למה כל סרטון קיבל את הצבע שלו.
"""
import csv
import os
import sys
import time
from collections import defaultdict

from checker.fetch import FetchError
from checker.pipeline import analyze, analyze_url

LABELS = os.path.join("tests", "labels.csv")
VIDEOS = os.path.join("tests", "videos")
OUT = "results.csv"

FAKE = "מזויף"
RED = "אדום"

# חמש הבדיקות, לפי הסדר שבו הן מודפסות ונשמרות בטבלה
CHECK_NAMES = {"signature": "חתימה", "source": "מקור", "image": "תמונה",
               "audio": "קול", "content": "תוכן"}

# שגיאות שהן מצב קבוע ולא תקלה (בדיקה שעוד לא נבנתה). לא מדפיסים אותן בכל שורה.
KNOWN_ERRORS = ("not implemented",)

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
    image_details = getattr(results.get("image"), "details", None) or {}
    cols["image_frames"] = " ".join(str(round(s * 100)) for s in image_details.get("frame_scores", []))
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


def scores_line(cols: dict) -> str:
    """שורה קצרה למסך, למשל: "חתימה - | מקור - | תמונה 12% (5 8 12 30) | קול - | תוכן 10%"."""
    parts = []
    for name, label in CHECK_NAMES.items():
        value = cols.get(f"score_{name}", "")
        text = f"{label} -" if value == "" else f"{label} {value}%"
        if name == "image" and cols.get("image_frames"):
            text += f" ({cols['image_frames']})"
        parts.append(text)
    line = " | ".join(parts)
    if cols.get("patterns"):
        line += f"\n   דפוסי הונאה: {cols['patterns']}"
    if cols.get("errors"):
        line += f"\n   ✗ בדיקה שנכשלה: {cols['errors']}"
    return line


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

    out_rows = []
    by_type = defaultdict(lambda: {"total": 0, "caught": 0})
    real_total = real_false_alarm = 0
    fake_total = fake_caught = 0
    skipped = 0
    os.environ.setdefault("SIGHTENGINE_CACHE", DEFAULT_CACHE)  # חוסך במכסה בהרצות חוזרות
    warning = keys_warning()
    if warning:
        print(warning + "\n")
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
    print(f"התוצאות המלאות נשמרו ב-{OUT}")


if __name__ == "__main__":
    main()
