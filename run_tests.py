"""מריץ את האפליקציה על כל סרטוני הבדיקה ומודד כמה היא צודקת.

1. שמים סרטונים בתיקייה tests/videos/ (היא לא עולה לגיט, כדי לא לפרסם סרטונים).
2. ממלאים שורה לכל סרטון ב-tests/labels.csv.
3. מריצים:  python run_tests.py
התוצאות נשמרות ב-results.csv ומודפסות למסך.
"""
import csv
import os
import sys
import time
from collections import defaultdict

from checker.pipeline import analyze

LABELS = os.path.join("tests", "labels.csv")
VIDEOS = os.path.join("tests", "videos")
OUT = "results.csv"

FAKE = "מזויף"


def main():
    if not os.path.exists(LABELS):
        sys.exit(f"לא מצאתי את {LABELS}")

    with open(LABELS, encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("file") or "").strip()]

    out_rows = []
    by_type = defaultdict(lambda: {"total": 0, "caught": 0})
    real_total = real_false_alarm = 0
    fake_total = fake_caught = 0

    for row in rows:
        path = os.path.join(VIDEOS, row["file"].strip())
        expected = row["expected"].strip()
        if not os.path.exists(path):
            print(f"⚠️  חסר קובץ: {path}")
            continue

        start = time.time()
        try:
            verdict, _results = analyze(path)
            color = verdict.color
        except Exception as exc:
            color = f"שגיאה: {exc}"
        seconds = round(time.time() - start, 1)

        is_fake = expected == FAKE
        if is_fake:
            fake_total += 1
            caught = color == "אדום"
            fake_caught += caught
            kind = row.get("danger_type", "").strip() or "לא צוין"
            by_type[kind]["total"] += 1
            by_type[kind]["caught"] += caught
        else:
            real_total += 1
            real_false_alarm += color == "אדום"

        print(f"{row['file']}: ציפינו ל-{expected}, קיבלנו {color} ({seconds} שניות)")
        out_rows.append({**row, "result": color, "seconds": seconds})

    if out_rows:
        with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
            writer.writeheader()
            writer.writerows(out_rows)

    print("\n=== סיכום ===")
    if real_total:
        print(f"אזעקות שווא (סרטון אמיתי שסומן אדום): {real_false_alarm} מתוך {real_total}"
              "  ← המספר הכי חשוב, צריך להיות קרוב ל-0")
    if fake_total:
        print(f"זיופים שנתפסו (אדום): {fake_caught} מתוך {fake_total}")
        for kind, s in sorted(by_type.items()):
            print(f"   {kind}: {s['caught']} מתוך {s['total']}")
    print(f"התוצאות המלאות נשמרו ב-{OUT}")


if __name__ == "__main__":
    main()
