"""מריץ את האפליקציה על כל הסרטונים ברשימת הבדיקה ומודד כמה היא צודקת.

לא צריך להוריד סרטונים: ב-tests/labels.csv כותבים קישור לכל סרטון (עמודה url)
ואת התשובה הנכונה (עמודה expected). הסקריפט מוריד, בודק ומוחק כל סרטון בעצמו.
אפשר גם לשים קובץ ב-tests/videos/ ולכתוב את השם שלו בעמודה file.

להרצה:  python run_tests.py
התוצאות נשמרות ב-results.csv ומודפסות למסך.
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


def check_row(row):
    """מחזיר (צבע או None, הודעה)."""
    file_name = (row.get("file") or "").strip()
    url = (row.get("url") or "").strip()
    path = os.path.join(VIDEOS, file_name) if file_name else ""
    try:
        if path and os.path.exists(path):
            verdict, _ = analyze(path)
        elif url:
            verdict, _ = analyze_url(url)
        else:
            return None, "אין קישור ואין קובץ"
        return verdict.color, verdict.headline
    except FetchError as exc:
        return None, f"הורדה נכשלה: {exc}"
    except Exception as exc:
        return None, f"שגיאה: {exc}"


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

    for i, row in enumerate(rows, 1):
        expected = (row.get("expected") or "").strip()
        name = (row.get("file") or row.get("url") or "").strip()
        start = time.time()
        color, message = check_row(row)
        seconds = round(time.time() - start, 1)

        if color is None:
            skipped += 1
            print(f"{i}. ⚠️  {name}\n   {message}")
        else:
            print(f"{i}. ציפינו ל: {expected} | קיבלנו: {color} ({seconds} שניות)\n   {name}")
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

        out_rows.append({**row, "result": color or "", "message": message, "seconds": seconds})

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
