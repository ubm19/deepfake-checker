"""מאמן את "המוח" (checker/brain.py) ובודק אותו בכנות.

להרצה:
    python train_brain.py                      # מתוך tests/brain_data.csv
    python train_brain.py results.csv          # מתוך תוצאות של run_tests.py (אפשר כמה קבצים)
    python train_brain.py --dry results.csv    # רק בדיקה, בלי לשמור משקלים חדשים

מה הוא מדפיס:
1. "השאר-אחד-בחוץ": לכל סרטון מאמנים על כל השאר ומנחשים אותו. זה הציון ההוגן.
2. אם יש עמודה set: מאמנים רק על "discovery" (הסרטונים הישנים) ובודקים על "validation" (החדשים).
3. השוואה לטביעת האצבע לבד, כדי לראות אם המוח באמת מוסיף משהו.
4. אילו מספרים הכי חשובים למוח (המשקלים).
בסוף הוא שומר את המשקלים ב-checker/brain_weights.json (אלא אם ביקשו --dry).
"""
import csv
import json
import sys
from datetime import date

import numpy as np

from checker import brain

DEFAULT_DATA = "tests/brain_data.csv"
FAKE = "מזויף"


def values_from_row(row: dict) -> dict:
    """שורה מ-results.csv הופכת למילון של מספרים, באותם שמות כמו ב-brain.values_from_results."""
    values = {}
    score = (row.get("score_fingerprint") or "").strip()
    if score:
        values["fingerprint"] = float(score) / 100
    elif str(row.get("fingerprint_ran", "")).strip() == "1":
        values["fingerprint"] = 0.0  # רצה ולא מצאה רמז
    for name, _label, _how in brain.ALL:
        raw = (row.get(name) or "").strip() if name != "fingerprint" else ""
        if raw:
            values[name] = float(raw)
    return values


def load_rows(paths: list):
    """קורא קבצי CSV. מחזיר (מספרים, תוויות 1=מזויף, שם הקבוצה). שורות בלי מדידות מדלגים."""
    rows, labels, sets = [], [], []
    for path in paths:
        with open(path, encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                values = values_from_row(row)
                if sum(name in values for name, _l, _h in brain.FEATURES) < len(brain.FEATURES) // 2:
                    continue  # הסרטון לא נבדק, או שהתנועה והצבע לא רצו
                rows.append(values)
                labels.append(1 if (row.get("expected") or "").strip() == FAKE else 0)
                sets.append((row.get("set") or "").strip())
    return rows, labels, sets


def auc(scores, labels) -> float:
    """הסיכוי שזיוף אקראי יקבל ציון גבוה יותר מסרטון אמיתי אקראי. 0.5 = ניחוש, 1 = מושלם."""
    fakes = [s for s, y in zip(scores, labels) if y == 1]
    reals = [s for s, y in zip(scores, labels) if y == 0]
    wins = sum(1.0 if f > r else 0.5 if f == r else 0.0 for f in fakes for r in reals)
    return wins / (len(fakes) * len(reals))


def report(title: str, scores, labels) -> str:
    """שורה אחת: AUC, ובשני ספים כמה זיופים נתפסו וכמה אמיתיים סומנו בטעות."""
    fakes = [s for s, y in zip(scores, labels) if y == 1]
    reals = [s for s, y in zip(scores, labels) if y == 0]
    top_real = max(reals)  # סף שבו אף סרטון אמיתי לא מסומן
    at_zero = sum(f > top_real for f in fakes)
    caught = sum(f >= 0.5 for f in fakes)
    false = sum(r >= 0.5 for r in reals)
    return (f"{title}: AUC {auc(scores, labels):.2f} | מעל 50%: תפס {caught} מתוך {len(fakes)} זיופים, "
            f"סימן בטעות {false} מתוך {len(reals)} אמיתיים | בלי אף אזעקת שווא: היה תופס {at_zero}")


def main(argv: list) -> None:
    dry = "--dry" in argv
    paths = [a for a in argv if not a.startswith("--")] or [DEFAULT_DATA]
    rows, labels, sets = load_rows(paths)
    print(f"{len(rows)} סרטונים ({sum(labels)} מזויפים, {len(labels) - sum(labels)} אמיתיים). "
          f"עונש L2 = {brain.LAMBDA}\n")

    fingerprint = [r.get("fingerprint", 0.0) for r in rows]
    print(report("טביעת אצבע לבד (להשוואה)", fingerprint, labels))
    print(report("המוח, השאר-אחד-בחוץ      ", brain.leave_one_out(rows, labels), labels))

    old = [i for i, s in enumerate(sets) if s == "discovery"]
    new = [i for i, s in enumerate(sets) if s == "validation"]
    if old and new:
        model = brain.train([rows[i] for i in old], [labels[i] for i in old])
        scores = brain.predict(model, [rows[i] for i in new])
        print(report("המוח, אימון על הישנים ובדיקה על החדשים", scores, [labels[i] for i in new]))
        print(report("טביעת אצבע לבד על החדשים", [fingerprint[i] for i in new], [labels[i] for i in new]))

    model = brain.train(rows, labels)
    print("\nהמשקלים (חיובי = דוחף לכיוון מזויף, שלילי = לכיוון אמיתי):")
    for (_name, label, _how), weight in sorted(zip(brain.ALL, model["weights"]), key=lambda t: -abs(t[1])):
        control = " (משתנה בקרה, לא משפיע על הציון)" if _name in model["controls"] else ""
        print(f"   {weight:+.2f}  {label}{control}")

    if dry:
        print("\n--dry: לא שומרים משקלים.")
        return
    model.update({"trained_on": len(rows), "fakes": sum(labels), "date": date.today().isoformat()})
    with open(brain.WEIGHTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(model, fh, ensure_ascii=False, indent=1)
    print(f"\nהמשקלים נשמרו ב-{brain.WEIGHTS_PATH}")


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main(sys.argv[1:])
