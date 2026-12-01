"""המוח: נוסחה אחת שלנו שמשקללת את כל המספרים של המנוע העצמאי. בלי שום מודל מוכן, רק numpy.

איך זה עובד, במילים פשוטות:
1. לכל סרטון יש רשימת מספרים: טביעת האצבע, התנועה (check_motion) והצבע והאור (check_color).
2. "מיישרים" כל מספר (למשל לוגריתם למספרים שיכולים להיות גם 0.001 וגם 30), ואז מנרמלים:
   מחסירים את הממוצע ומחלקים בסטיית התקן, כדי שכל המספרים יהיו באותו סדר גודל.
3. רגרסיה לוגיסטית: לכל מספר יש משקל. מכפילים כל מספר במשקל שלו, מחברים, ומעבירים בפונקציה
   הלוגיסטית 1/(1+e^-x), שהופכת כל סכום לסיכוי בין 0 ל-1.
4. את המשקלים "לומדים" מהסרטונים המסומנים, בשיטת ניוטון, עם עונש על משקלים גדולים (L2).
   העונש שומר שהנוסחה לא "תשנן" את הסרטונים שלנו במקום ללמוד דפוס כללי.

משתנה בקרה (ביטים לפיקסל): גילינו שהזיופים ברשימה שלנו דחוסים יותר מהאמיתיים (PR #15). אם המוח
יראה את הדחיסה, הוא ילמד "דחוס = מזויף", וזה לא נכון בעולם האמיתי. לכן הדחיסה נכנסת ללמידה, כדי
שהמשקלים של שאר המספרים ילמדו "בניכוי הדחיסה", אבל בחישוב הציון היא מקבלת ערך ממוצע ולא משפיעה.

הבדיקה ניסיונית: השופט לא רואה אותה. את המשקלים מאמנים ובודקים עם train_brain.py.
"""
from __future__ import annotations  # כדי ש-"np.ndarray" בחתימות לא יישבר כשאין numpy

import json
import math
import os

try:
    import numpy as np
except ImportError:  # בלי numpy המוח לא רץ (למשל בשלב הסיכום ב-GitHub)
    np = None

from .types import CheckResult

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "brain_weights.json")

# (שם המספר, שם בעברית, איך מיישרים אותו). השמות כמו בעמודות של results.csv (run_tests.py).
FEATURES = [
    ("fingerprint", "טביעת אצבע של הקובץ", "plain"),
    ("motion_jitter", "רעידות מצלמה", "log"),
    ("motion_volatility", "תנודתיות השינוי", "log"),
    ("motion_coherence", "דמיון יתר בין פריימים", "closeness"),
    ("motion_volatility_small", "תנודתיות בתמונה קטנה", "log"),
    ("color_flicker", "הבהוב בהירות", "log"),
    ("color_drift", "נדידת צבע", "log"),
    ("color_bright_clip", "פיקסלים שרופים", "sqrt"),
    ("color_dark_clip", "פיקסלים שחורים", "sqrt"),
    ("color_chroma_p95", "עוצמת צבע", "plain"),
    ("color_saturation", "רוויה", "plain"),
    ("color_boiling", "רתיחה באזורים שטוחים", "log"),
    ("color_spectral_slope", "שיפוע הספקטרום", "plain"),
]
CONTROLS = [("color_bpp", "ביטים לפיקסל", "log")]  # נלמדים, אבל לא משפיעים על הציון (ראו למעלה)
ALL = FEATURES + CONTROLS

LAMBDA = 3.0  # כמה חזק העונש על משקלים גדולים. נקבע מראש, לפני שראינו תוצאות, ולא כוונן עליהן


def transform(value, how: str):
    """מיישר מספר אחד לפני החישוב. None נשאר None (אין מדידה)."""
    if value is None:
        return None
    value = float(value)
    if how == "log":  # מספרים שנעים בין 0.001 ל-30: הלוגריתם מקרב אותם
        return math.log(max(value, 0.0) + 1e-3)
    if how == "closeness":  # דמיון קרוב ל-1: כמה "תשיעיות" יש בו (0.99 -> 2, 0.999 -> 3)
        return -math.log10(max(1.0 - value, 0.0) + 1e-4)
    if how == "sqrt":  # שברים קטנים כמו 0.001 של פיקסלים שרופים
        return math.sqrt(max(value, 0.0))
    return value


def sigmoid(x):
    """הפונקציה הלוגיסטית: הופכת כל מספר לסיכוי בין 0 ל-1."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def matrix(rows: list) -> np.ndarray:
    """רשימה של מילונים (שם -> ערך גולמי) הופכת למטריצה של ערכים מיושרים. חסר = nan."""
    out = np.full((len(rows), len(ALL)), np.nan)
    for i, row in enumerate(rows):
        for j, (name, _label, how) in enumerate(ALL):
            value = transform(row.get(name), how)
            if value is not None:
                out[i, j] = value
    return out


def standardize(X: np.ndarray, mean=None, std=None):
    """מחסיר ממוצע ומחלק בסטיית תקן. ערך חסר הופך ל-0, כלומר "ממוצע", כך שהוא לא משפיע."""
    if mean is None:
        mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        std[~(std > 1e-9)] = 1.0  # מספר שלא משתנה בכלל: לא מחלקים באפס
    Z = (X - mean) / std
    return np.nan_to_num(Z, nan=0.0), mean, std


def fit(Z: np.ndarray, y: np.ndarray, lam: float = LAMBDA, steps: int = 50):
    """רגרסיה לוגיסטית עם עונש L2, בשיטת ניוטון. מחזיר (bias, weights)."""
    n, d = Z.shape
    A = np.hstack([np.ones((n, 1)), Z])  # עמודה של 1 בשביל ה-bias
    w = np.zeros(d + 1)
    penalty = lam * np.eye(d + 1)
    penalty[0, 0] = 0.0  # לא מענישים את ה-bias
    for _ in range(steps):
        p = sigmoid(A @ w)
        gradient = A.T @ (p - y) + penalty @ w
        hessian = A.T @ (A * (p * (1 - p))[:, None]) + penalty
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return float(w[0]), w[1:]


def score_z(z: np.ndarray, bias: float, weights: np.ndarray) -> np.ndarray:
    """הציון של שורה (או שורות) מנורמלות. משתני הבקרה מקבלים 0 (= ממוצע), ולכן לא משפיעים."""
    z = np.array(z, dtype=float, copy=True)
    z[..., len(FEATURES):] = 0.0
    return sigmoid(z @ weights + bias)


def train(rows: list, labels: list, lam: float = LAMBDA) -> dict:
    """מאמן על כל השורות ומחזיר את כל מה שצריך כדי לחשב ציון לסרטון חדש."""
    X = matrix(rows)
    Z, mean, std = standardize(X)
    bias, weights = fit(Z, np.array(labels, dtype=float), lam)
    return {"features": [name for name, _l, _h in ALL], "controls": [name for name, _l, _h in CONTROLS],
            "mean": mean.tolist(), "std": std.tolist(), "bias": bias, "weights": weights.tolist(),
            "lambda": lam}


def predict(model: dict, rows: list) -> np.ndarray:
    """הציון (0 עד 1) לכל שורה, לפי מודל שאומן ב-train."""
    if model["features"] != [name for name, _l, _h in ALL]:
        raise ValueError("הקובץ של המשקלים לא מתאים לרשימת המספרים. צריך לאמן מחדש (train_brain.py).")
    Z, _m, _s = standardize(matrix(rows), np.array(model["mean"]), np.array(model["std"]))
    return score_z(Z, model["bias"], np.array(model["weights"]))


def leave_one_out(rows: list, labels: list, lam: float = LAMBDA) -> np.ndarray:
    """בדיקה הוגנת: לכל סרטון, מאמנים על כל השאר בלעדיו ומנחשים אותו. מחזיר ניחוש לכל סרטון."""
    out = np.zeros(len(rows))
    for i in range(len(rows)):
        others = [j for j in range(len(rows)) if j != i]
        model = train([rows[j] for j in others], [labels[j] for j in others], lam)
        out[i] = predict(model, [rows[i]])[0]
    return out


def contributions(model: dict, row: dict) -> list:
    """כמה כל מספר דחף את הציון למעלה (חיובי) או למטה (שלילי). בלי משתני הבקרה."""
    Z, _m, _s = standardize(matrix([row]), np.array(model["mean"]), np.array(model["std"]))
    parts = Z[0, :len(FEATURES)] * np.array(model["weights"])[:len(FEATURES)]
    return sorted(((label, float(v)) for (_n, label, _h), v in zip(FEATURES, parts)),
                  key=lambda item: abs(item[1]), reverse=True)


def values_from_results(results: dict) -> dict:
    """אוסף מהתוצאות של הבדיקות את המספרים שהמוח צריך, באותם שמות כמו ב-results.csv."""
    values = {}
    fingerprint = results.get("fingerprint")
    if fingerprint is not None and fingerprint.error is None:
        values["fingerprint"] = fingerprint.fake_score or 0.0  # רצה ולא מצאה רמז = 0
    for name, _label, _how in ALL:
        if name == "fingerprint":
            continue
        check, key = name.split("_", 1)  # "color_bpp" -> results["color"].details["bpp"]
        res = results.get(check)
        if res is not None and res.details.get(key) is not None:
            values[name] = res.details[key]
    return values


def load(path: str = WEIGHTS_PATH):
    """קורא את המשקלים מהקובץ, או None אם אין קובץ."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def check(results: dict, path: str = WEIGHTS_PATH) -> CheckResult:
    """בדיקה "מסכמת": מקבלת את התוצאות של כל הבדיקות האחרות (לא את הסרטון) ומחזירה ציון."""
    if np is None:
        return CheckResult("brain", None, 0.0, ["המוח לא מותקן כאן."], error="not installed: numpy")
    try:
        model = load(path)
        if model is None:
            return CheckResult("brain", None, 0.0, ["המוח עוד לא אומן."], error="no weights")
        values = values_from_results(results)
        measured = sum(name in values for name, _l, _h in FEATURES)
        if measured < len(FEATURES) // 2:  # התנועה והצבע לא רצו: אין על מה לחשב
            return CheckResult("brain", None, 0.0, ["אין מספיק מדידות כדי שהמוח יחליט."],
                               error=f"only {measured} of {len(FEATURES)} measurements")
        score = float(predict(model, [values])[0])
        parts = contributions(model, values)
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return CheckResult("brain", None, 0.0, ["המוח לא הצליח לחשב הפעם."],
                           error=f"{type(exc).__name__}: {exc}"[:300])
    top = parts[0][0] if parts else ""
    reason = f"המוח (נוסחה שלנו, בלי מודל) נותן {round(score * 100)}% שזה AI. הכי השפיע: {top}."
    return CheckResult("brain", score, 0.3, [reason],
                       details={"top": [(label, round(v, 3)) for label, v in parts[:3]],
                                "measured": measured})
