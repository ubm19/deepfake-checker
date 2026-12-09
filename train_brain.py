"""מאמן את "המוח" (checker/brain.py) ובודק אותו בכנות, בשיטה מדעית.

להרצה:
    python train_brain.py                      # מתוך tests/brain_data.csv
    python train_brain.py results.csv          # מתוך תוצאות של run_tests.py (אפשר כמה קבצים)
    python train_brain.py --dry results.csv    # רק בדיקה, בלי לשמור משקלים חדשים
    python train_brain.py --permutations 0     # בלי מבחן הערבוב (מהיר יותר)

מה הוא מדפיס:
1. "השאר-אחד-בחוץ": לכל סרטון מאמנים על כל השאר ומנחשים אותו. זה הציון ההוגן.
2. טווח ביטחון של 95% ל-AUC (bootstrap): דוגמים את הסרטונים שוב ושוב עם החזרה, ורואים כמה
   ה-AUC "זז". טווח רחב = מעט נתונים, אסור להסיק הרבה.
3. מבחן ערבוב (permutation test): מערבבים את התשובות הנכונות באקראי ומאמנים שוב. אם המוח
   מצליח כמעט כמו עם התשובות האמיתיות, ההצלחה שלו היא מקרית. p קטן = לא מקרי.
4. אם יש עמודה set: "קדימה בזמן". לכל סבב (SET_ORDER) מאמנים על הסבבים שלפניו ובודקים עליו,
   גם לכל קבוצת מספרים לבד (טביעת אצבע / תנועה / צבע / קול), כדי לראות מי באמת תורם.
5. המשקלים. בסוף הוא שומר אותם ב-checker/brain_weights.json (אלא אם ביקשו --dry),
   וגם את המשקלים של "המוח הקטן" (רק brain.STABLE) ב-checker/brain_weights_small.json,
   ואת הממוצעים של "מדד הניקיון" (brain.CLEAN_SIGNS, בלי לימוד) ב-checker/brain_weights_clean.json.
"""
import csv
import json
import sys
from datetime import date

import numpy as np

from checker import brain

DEFAULT_DATA = "tests/brain_data.csv"
FAKE = "מזויף"
BOOTSTRAP = 2000  # כמה פעמים דוגמים מחדש בשביל טווח הביטחון
PERMUTATIONS = 100  # כמה פעמים מערבבים במבחן הערבוב
# סבבי הבדיקה (עמודה set ב-tests/brain_data.csv), לפי הסדר שבו נאספו. סבב חדש מוסיפים בסוף.
SET_ORDER = ("discovery", "validation", "set3", "set4", "set5", "set6", "set7", "set8", "set9")


def values_from_row(row: dict) -> dict:
    """שורה מ-results.csv הופכת למילון של מספרים, באותם שמות כמו ב-brain.values_from_results."""
    values = brain.platform_values(row.get("url"))  # משתני בקרה, רק לאימון
    score = (row.get("score_fingerprint") or "").strip()
    if score:
        values["fingerprint"] = float(score) / 100
    elif str(row.get("fingerprint_ran", "")).strip() == "1":
        values["fingerprint"] = 0.0  # רצה ולא מצאה רמז
    if "platform_ai_flags" in row:  # תווית ה-AI של טיקטוק: עמודה מלאה = יש תווית
        values["label_platform_ai"] = 1.0 if (row.get("platform_ai_flags") or "").strip() else 0.0
    for name, _label, _how in brain.ALL:
        if name in ("fingerprint", "label_platform_ai") or name.startswith("platform_"):
            continue
        raw = (row.get(name) or "").strip()
        if raw:
            values[name] = float(raw)
    return values


def load_rows(paths: list, urls: list = None):
    """קורא קבצי CSV. מחזיר (מספרים, תוויות 1=מזויף, שם הקבוצה). שורות בלי מדידות מדלגים.

    urls: אם נותנים רשימה ריקה, היא מתמלאת בקישורים של השורות שנכנסו, באותו סדר.
    """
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
                if urls is not None:
                    urls.append((row.get("url") or "").strip())
    return rows, labels, sets


CLAIMED_AI = "נטען בטעות שזה AI"  # כך מסומנים ב-labels.csv סרטונים אמיתיים שאנשים טענו שהם AI
LABELS_PATH = "tests/labels.csv"


def real_kind(expected: str, note: str) -> str:
    """איזה סוג של סרטון אמיתי זה: הכי חשוב לדעת אם המוח טועה דווקא על אלה "שנטען שהם AI"."""
    if CLAIMED_AI in (note or ""):
        return "אמיתי שנטען בטעות שהוא AI"
    if (expected or "").strip() == "אמיתי, הקשר שקרי":
        return "אמיתי בהקשר שקרי"
    return "אמיתי (מקורי)"


def by_real_kind(scores, labels, urls, labels_path: str = LABELS_PATH) -> list:
    """שורות דוח: לכל סוג של סרטון אמיתי, כמה המוח מבדיל בינו לבין הזיופים, וכמה מהם קיבלו ציון גבוה."""
    try:
        with open(labels_path, encoding="utf-8-sig") as fh:
            info = {r["url"].strip(): (r.get("expected"), r.get("note")) for r in csv.DictReader(fh)}
    except OSError:
        return []
    fakes = [s for s, y in zip(scores, labels) if y == 1]
    groups = {}
    for s, y, u in zip(scores, labels, urls):
        if y == 0 and u in info:
            groups.setdefault(real_kind(*info[u]), []).append(s)
    lines = []
    for kind, values in sorted(groups.items()):
        a = auc(fakes + values, [1] * len(fakes) + [0] * len(values))
        lines.append(f"   {kind}: {len(values)} סרטונים | AUC מול הזיופים {a:.2f} | "
                     f"קיבלו 50% ומעלה: {sum(v >= 0.5 for v in values)} | 70% ומעלה: {sum(v >= 0.7 for v in values)}")
    return lines


def auc(scores, labels) -> float:
    """הסיכוי שזיוף אקראי יקבל ציון גבוה יותר מסרטון אמיתי אקראי. 0.5 = ניחוש, 1 = מושלם."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    fakes, reals = scores[labels == 1], scores[labels == 0]
    if len(fakes) == 0 or len(reals) == 0:
        return float("nan")
    greater = (fakes[:, None] > reals[None, :]).mean()
    equal = (fakes[:, None] == reals[None, :]).mean()
    return float(greater + 0.5 * equal)


def bootstrap_ci(scores, labels, reps: int = BOOTSTRAP, seed: int = 0):
    """טווח ביטחון של 95% ל-AUC: דוגמים סרטונים עם החזרה, ולוקחים את האחוזון ה-2.5 וה-97.5."""
    rng = np.random.default_rng(seed)
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    values = []
    for _ in range(reps):
        idx = rng.integers(0, len(scores), len(scores))
        if 0 < labels[idx].sum() < len(idx):  # צריך גם זיופים וגם אמיתיים בדגימה
            values.append(auc(scores[idx], labels[idx]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def permutation_p(rows, labels, observed: float, n: int = PERMUTATIONS, seed: int = 0) -> float:
    """כמה סביר לקבל AUC כזה במקרה: מערבבים את התוויות n פעמים ומאמנים מחדש בכל פעם."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        shuffled = list(rng.permutation(labels))
        if auc(brain.leave_one_out(rows, shuffled), shuffled) >= observed:
            hits += 1
    return (hits + 1) / (n + 1)


def report(title: str, scores, labels) -> str:
    """שורה אחת: AUC עם טווח ביטחון, ובשני ספים כמה זיופים נתפסו וכמה אמיתיים סומנו בטעות."""
    fakes = [s for s, y in zip(scores, labels) if y == 1]
    reals = [s for s, y in zip(scores, labels) if y == 0]
    lo, hi = bootstrap_ci(scores, labels)
    top_real = max(reals)  # סף שבו אף סרטון אמיתי לא מסומן
    at_zero = sum(f > top_real for f in fakes)
    caught = sum(f >= 0.5 for f in fakes)
    false = sum(r >= 0.5 for r in reals)
    return (f"{title}: AUC {auc(scores, labels):.2f} (95%: {lo:.2f}–{hi:.2f}) | מעל 50%: תפס {caught} מתוך "
            f"{len(fakes)} זיופים, סימן בטעות {false} מתוך {len(reals)} אמיתיים | "
            f"בלי אף אזעקת שווא: היה תופס {at_zero}")


# קבוצות של מספרים, כדי לבדוק כמה כל קבוצה תורמת (משתני הבקרה נכנסים תמיד)
GROUPS = {
    "טביעת אצבע": ["fingerprint"],
    "תנועה": [n for n, _l, _h in brain.FEATURES if n.startswith("motion_")],
    "צבע ואור": [n for n, _l, _h in brain.FEATURES if n.startswith("color_")],
    "קול": [n for n, _l, _h in brain.FEATURES if n.startswith("voice_")],
    "תווית טיקטוק": ["label_platform_ai"],
    "טביעת אצבע + תווית": ["fingerprint", "label_platform_ai"],
    "המנוע המתמטי (תנועה + צבע + קול)": [n for n, _l, _h in brain.FEATURES
                                          if n.split("_")[0] in ("motion", "color", "voice")],
    "הכול": [n for n, _l, _h in brain.FEATURES],
    # שימו לב: את הקבוצה הזו בחרנו אחרי שראינו את כל ארבעת הסבבים. לכן רק סבב 5 הוא מבחן הוגן שלה
    "יציבים (המוח הקטן)": list(brain.STABLE),
}


def main(argv: list) -> None:
    dry = "--dry" in argv
    permutations = PERMUTATIONS
    if "--permutations" in argv:
        permutations = int(argv[argv.index("--permutations") + 1])
        argv = [a for i, a in enumerate(argv) if a != "--permutations" and argv[i - 1] != "--permutations"]
    paths = [a for a in argv if not a.startswith("--")] or [DEFAULT_DATA]
    urls = []
    rows, labels, sets = load_rows(paths, urls)
    print(f"{len(rows)} סרטונים ({sum(labels)} מזויפים, {len(labels) - sum(labels)} אמיתיים). "
          f"עונש L2 = {brain.LAMBDA}\n")

    fingerprint = [r.get("fingerprint", 0.0) for r in rows]
    print(report("טביעת אצבע לבד (להשוואה)", fingerprint, labels))
    loo = brain.leave_one_out(rows, labels)
    print(report("המוח, השאר-אחד-בחוץ      ", loo, labels))
    kinds = by_real_kind(loo, labels, urls)
    if kinds:
        print("   לפי סוג הסרטון האמיתי (השאר-אחד-בחוץ):")
        print("\n".join(kinds))
    if permutations:
        p = permutation_p(rows, labels, auc(loo, labels), permutations)
        print(f"   מבחן ערבוב ({permutations} פעמים): p = {p:.3f}"
              f"{'  ← כנראה לא מקרי' if p < 0.05 else '  ← יכול להיות מקרי'}")

    # מבחן "קדימה בזמן": לכל סבב, מאמנים רק על הסבבים שנאספו לפניו ובודקים עליו.
    # ככה כל סבב הוא מבחן נקי, כמו סרטונים חדשים שהמוח עוד לא ראה.
    for k, name in enumerate(SET_ORDER[1:], 1):
        before = SET_ORDER[:k]
        old = [i for i, s in enumerate(sets) if s in before]
        new = [i for i, s in enumerate(sets) if s == name]
        if not old or not new:
            continue
        print(f"\nאימון על {' + '.join(before)} ({len(old)}) ובדיקה על {name} ({len(new)}), לכל קבוצת מספרים:")
        new_labels = [labels[i] for i in new]
        for title, names in GROUPS.items():
            model = brain.train([rows[i] for i in old], [labels[i] for i in old], names=names)
            print("   " + report(title, brain.predict(model, [rows[i] for i in new]), new_labels))
        # מדד הניקיון לא לומד מהתשובות. אבל את הכיוונים שלו בחרנו אחרי שראינו את סבבים 1 עד 5,
        # ולכן רק על סבב 6 והלאה המספר הזה הוגן
        clean = brain.fit_clean([rows[i] for i in old])
        print("   " + report("מדד הניקיון (בלי לימוד)", brain.predict_clean(clean, [rows[i] for i in new]), new_labels))

    model = brain.train(rows, labels)
    print("\nהמשקלים (חיובי = דוחף לכיוון מזויף, שלילי = לכיוון אמיתי):")
    for name, weight in sorted(zip(model["features"], model["weights"]), key=lambda t: -abs(t[1])):
        control = " (משתנה בקרה, לא משפיע על הציון)" if name in model["controls"] else ""
        print(f"   {weight:+.2f}  {brain.SPEC[name][0]}{control}")

    small = brain.train(rows, labels, names=list(brain.STABLE))
    print("\nהמוח הקטן (רק המספרים היציבים):")
    for name, weight in sorted(zip(small["features"], small["weights"]), key=lambda t: -abs(t[1])):
        if name not in small["controls"]:
            print(f"   {weight:+.2f}  {brain.SPEC[name][0]}")

    if dry:
        print("\n--dry: לא שומרים משקלים.")
        return
    stamp = {"trained_on": len(rows), "fakes": sum(labels), "date": date.today().isoformat()}
    clean = brain.fit_clean(rows)
    for path, m in ((brain.WEIGHTS_PATH, model), (brain.SMALL_WEIGHTS_PATH, small),
                    (brain.CLEAN_WEIGHTS_PATH, clean)):
        m.update(stamp)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(m, fh, ensure_ascii=False, indent=1)
        print(f"המשקלים נשמרו ב-{path}")


if __name__ == "__main__":
    main(sys.argv[1:])
