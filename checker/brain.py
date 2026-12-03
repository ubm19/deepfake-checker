"""המוח: נוסחה אחת שלנו שמשקללת את כל המספרים של המנוע העצמאי. בלי שום מודל מוכן, רק numpy.

איך זה עובד, במילים פשוטות:
1. לכל סרטון יש רשימת מספרים: טביעת האצבע, התנועה (check_motion), הצבע והאור (check_color),
   הקול (check_voice) ותווית ה-AI של טיקטוק (tiktok_label).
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

# "המוח הקטן": מתחרה שנקבע מראש, לפני סבב 5. רק המספרים שהחזיקו בכל ארבעת הסבבים הראשונים
# (או שהם כבר חלק מכלל שנבדק): טביעת האצבע, תווית ה-AI של טיקטוק, והשקט הדיגיטלי בקול.
# אותם משתני בקרה כמו במוח הגדול. סבב 5 יגיד מי מנבא טוב יותר סרטונים חדשים: הגדול או הקטן.
SMALL_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "brain_weights_small.json")
STABLE = ("fingerprint", "label_platform_ai", "voice_digital_silence")

# "מדד הניקיון": מתחרה שלישי, שנקבע מראש לפני סבב 6. הוא בכלל לא לומד מהתשובות הנכונות.
# בחמשת הסבבים הראשונים, המספרים האלה היו תמיד באותו צד (אבל כל אחד לבד חלש מדי):
# בזיופים פחות הבהוב, פחות אור שרוף, פחות "רתיחה", ספקטרום תלול יותר (תמונה חלקה), יותר שקט
# דיגיטלי ויותר דמיון בין פריימים. כלומר: סרטוני AI "נקיים מדי". המדד הוא ממוצע פשוט שלהם,
# כל אחד בכיוון שקבענו כאן מראש (+1 = גבוה יותר בזיופים), אחרי נרמול לממוצע 0 וסטיית תקן 1.
# משקלים שווים בכוונה ("מודל ליניארי לא אופטימלי" של Dawes): עם מעט נתונים, הם יציבים יותר
# ממשקלים שלומדים, כי אין להם מה "ללמוד בטעות".
CLEAN_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "brain_weights_clean.json")
CLEAN_SIGNS = {
    "color_flicker": -1, "color_bright_clip": -1, "color_boiling": -1, "color_spectral_slope": -1,
    "voice_digital_silence": +1, "motion_coherence": +1,
}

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
    ("voice_noise_floor", "רעש רקע בקול", "plain"),  # check_voice.py, בדציבלים
    ("voice_digital_silence", "שקט דיגיטלי בקול", "sqrt"),
    ("label_platform_ai", "תווית AI של טיקטוק", "plain"),  # 1 = טיקטוק מסמנת את הסרטון כ-AI
]
# משתני בקרה: נלמדים, אבל לא משפיעים על הציון (ראו למעלה). הפלטפורמה נדרשת רק באימון:
# בזמן חישוב ציון היא ממילא מקבלת ערך ממוצע, אז לא צריך לדעת מאיפה הסרטון הגיע.
CONTROLS = [
    ("color_bpp", "ביטים לפיקסל", "log"),
    ("platform_tiktok", "פלטפורמה: טיקטוק", "plain"),  # X היא "ברירת המחדל", לכן אין לה עמודה
    ("platform_instagram", "פלטפורמה: אינסטגרם", "plain"),
    ("platform_other", "פלטפורמה: אחרת", "plain"),
]
ALL = FEATURES + CONTROLS
SPEC = {name: (label, how) for name, label, how in ALL}  # שם -> (שם בעברית, איך מיישרים)
CONTROL_NAMES = [name for name, _l, _h in CONTROLS]
ALL_NAMES = [name for name, _l, _h in ALL]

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


def platform_values(url: str) -> dict:
    """מאיזו פלטפורמה הסרטון (לפי הקישור), כמשתני בקרה של 0 או 1. בשביל האימון בלבד."""
    host = (url or "").split("/")[2].replace("www.", "") if "//" in (url or "") else ""
    name = {"tiktok.com": "tiktok", "instagram.com": "instagram", "x.com": "x", "twitter.com": "x"}.get(host, "other")
    return {f"platform_{p}": float(name == p) for p in ("tiktok", "instagram", "other")}


def matrix(rows: list, names: list = None) -> np.ndarray:
    """רשימה של מילונים (שם -> ערך גולמי) הופכת למטריצה של ערכים מיושרים. חסר = nan."""
    names = names or ALL_NAMES
    out = np.full((len(rows), len(names)), np.nan)
    for i, row in enumerate(rows):
        for j, name in enumerate(names):
            value = transform(row.get(name), SPEC[name][1])
            if value is not None:
                out[i, j] = value
    return out


def standardize(X: np.ndarray, mean=None, std=None):
    """מחסיר ממוצע ומחלק בסטיית תקן. ערך חסר הופך ל-0, כלומר "ממוצע", כך שהוא לא משפיע."""
    if mean is None:
        has_values = ~np.all(np.isnan(X), axis=0)  # עמודה בלי אף ערך (למשל אין פלטפורמה): ממוצע 0
        mean = np.zeros(X.shape[1])
        std = np.ones(X.shape[1])
        mean[has_values] = np.nanmean(X[:, has_values], axis=0)
        std[has_values] = np.nanstd(X[:, has_values], axis=0)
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


def train(rows: list, labels: list, lam: float = LAMBDA, names: list = None) -> dict:
    """מאמן על כל השורות ומחזיר את כל מה שצריך כדי לחשב ציון לסרטון חדש.

    names: לאמן רק על חלק מהמספרים (למשל "רק תנועה"), כדי לבדוק כמה כל קבוצה תורמת.
    משתני הבקרה תמיד נכנסים.
    """
    names = [n for n in (names or ALL_NAMES) if n not in CONTROL_NAMES] + CONTROL_NAMES
    Z, mean, std = standardize(matrix(rows, names))
    bias, weights = fit(Z, np.array(labels, dtype=float), lam)
    return {"features": names, "controls": CONTROL_NAMES, "mean": mean.tolist(), "std": std.tolist(),
            "bias": bias, "weights": weights.tolist(), "lambda": lam}


def predict(model: dict, rows: list) -> np.ndarray:
    """הציון (0 עד 1) לכל שורה. משתני הבקרה מקבלים 0 (= ממוצע), ולכן לא משפיעים על הציון."""
    names = model["features"]
    unknown = [n for n in names if n not in SPEC]
    if unknown:
        raise ValueError(f"מספרים לא מוכרים בקובץ המשקלים: {unknown}. צריך לאמן מחדש (train_brain.py).")
    Z, _m, _s = standardize(matrix(rows, names), np.array(model["mean"]), np.array(model["std"]))
    Z[:, [i for i, n in enumerate(names) if n in model["controls"]]] = 0.0
    return sigmoid(Z @ np.array(model["weights"]) + model["bias"])


def leave_one_out(rows: list, labels: list, lam: float = LAMBDA, names: list = None) -> np.ndarray:
    """בדיקה הוגנת: לכל סרטון, מאמנים על כל השאר בלעדיו ומנחשים אותו. מחזיר ניחוש לכל סרטון."""
    out = np.zeros(len(rows))
    for i in range(len(rows)):
        others = [j for j in range(len(rows)) if j != i]
        model = train([rows[j] for j in others], [labels[j] for j in others], lam, names)
        out[i] = predict(model, [rows[i]])[0]
    return out


def contributions(model: dict, row: dict) -> list:
    """כמה כל מספר דחף את הציון למעלה (חיובי) או למטה (שלילי). בלי משתני הבקרה."""
    names = model["features"]
    Z, _m, _s = standardize(matrix([row], names), np.array(model["mean"]), np.array(model["std"]))
    parts = Z[0] * np.array(model["weights"])
    return sorted(((SPEC[n][0], float(v)) for n, v in zip(names, parts) if n not in model["controls"]),
                  key=lambda item: abs(item[1]), reverse=True)


def values_from_results(results: dict) -> dict:
    """אוסף מהתוצאות של הבדיקות את המספרים שהמוח צריך, באותם שמות כמו ב-results.csv."""
    values = {}
    fingerprint = results.get("fingerprint")
    if fingerprint is not None and fingerprint.error is None:
        values["fingerprint"] = fingerprint.fake_score or 0.0  # רצה ולא מצאה רמז = 0
    source = results.get("source")
    if source is not None:  # תווית ה-AI של טיקטוק (tiktok_label.py): 1 או 0
        values["label_platform_ai"] = 1.0 if source.details.get("platform_ai_flags") else 0.0
    for name, _label, _how in ALL:
        if name in ("fingerprint", "label_platform_ai") or name.startswith("platform_"):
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


def reason_text(score: float, parts: list) -> str:
    """ההסבר למשתמש: הציון, ומה הכי דחף אותו לכיוון שלו.

    parts: הפלט של contributions (ממוין לפי הגודל, עם סימן: חיובי = העלה את הציון).
    עד משימה 35 כתבנו "הכי השפיע" על המספר הכי גדול, בלי לבדוק לאיזה כיוון הוא דחף. ב-251
    הסרטונים שהמוח אומן עליהם, ב-42 מהם הוא דחף דווקא לכיוון ההפוך מהציון. למשל ציון 59% עם
    "הכי השפיע: טביעת אצבע של הקובץ", כשטביעת האצבע בכלל לא מצאה רמז והורידה את הציון.
    מי שקורא את זה חושב שטביעת האצבע מצאה סימן ל-AI.
    עכשיו: בציון של 50% ומעלה כותבים מה הכי העלה אותו, ומתחת ל-50% מה הכי הוריד אותו.
    אם אין אף מספר שדחף לכיוון הזה, לא כותבים כלום (במקום לכתוב משהו לא נכון).
    """
    text = f"הניתוח המתמטי שלנו (נוסחה, בלי בינה מלאכותית) נותן {round(score * 100)}% שזה AI."
    up = score >= 0.5
    same_side = [label for label, value in parts if (value > 0 if up else value < 0)]
    if same_side:  # הרשימה ממוינת לפי הגודל, אז הראשון הוא החזק ביותר בכיוון הזה
        text += f" מה שהכי {'העלה' if up else 'הוריד'} את הציון: {same_side[0]}."
    return text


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
    reason = reason_text(score, parts)
    return CheckResult("brain", score, 0.3, [reason],
                       details={"top": [(label, round(v, 3)) for label, v in parts[:3]],
                                "measured": measured})


def fit_clean(rows: list) -> dict:
    """מדד הניקיון: רק הממוצע וסטיית התקן של כל מספר (בלי התשובות הנכונות, בלי לימוד משקלים)."""
    names = list(CLEAN_SIGNS)
    _Z, mean, std = standardize(matrix(rows, names))
    return {"kind": "clean_index", "features": names, "signs": [CLEAN_SIGNS[n] for n in names],
            "mean": mean.tolist(), "std": std.tolist()}


def predict_clean(model: dict, rows: list) -> np.ndarray:
    """ציון בין 0 ל-1: הממוצע של המספרים המנורמלים (כל אחד בכיוון שלו), דרך פונקציה לוגיסטית.

    מספר שחסר נחשב "ממוצע" (0), ולכן לא דוחף לאף כיוון.
    """
    Z, _m, _s = standardize(matrix(rows, model["features"]), np.array(model["mean"]), np.array(model["std"]))
    index = (Z * np.array(model["signs"], dtype=float)).mean(axis=1)
    return 1.0 / (1.0 + np.exp(-2.0 * index))


def check_clean(results: dict) -> CheckResult:
    """מדד הניקיון כבדיקה מסכמת. ניסיוני, רק בשביל ההשוואה בין המוחות."""
    if np is None:
        return CheckResult("brain_clean", None, 0.0, ["מדד הניקיון לא מותקן כאן."], error="not installed: numpy")
    try:
        model = load(CLEAN_WEIGHTS_PATH)
        if model is None:
            return CheckResult("brain_clean", None, 0.0, ["מדד הניקיון עוד לא חושב."], error="no weights")
        values = values_from_results(results)
        measured = sum(name in values for name in model["features"])
        if measured < len(model["features"]) // 2:
            return CheckResult("brain_clean", None, 0.0, ["אין מספיק מדידות למדד הניקיון."],
                               error=f"only {measured} of {len(model['features'])} measurements")
        score = float(predict_clean(model, [values])[0])
    except Exception as exc:  # חוק 1: בדיקה אף פעם לא זורקת שגיאה החוצה
        return CheckResult("brain_clean", None, 0.0, ["מדד הניקיון לא הצליח לחשב הפעם."],
                           error=f"{type(exc).__name__}: {exc}"[:300])
    reason = f"מדד הניקיון (ממוצע פשוט של סימנים ל\"נקי מדי\") נותן {round(score * 100)}%."
    return CheckResult("brain_clean", score, 0.2, [reason], details={"measured": measured})


def check_small(results: dict) -> CheckResult:
    """המוח הקטן (STABLE): אותה בדיקה, עם המשקלים של המוח הקטן. ניסיוני, רק בשביל ההשוואה."""
    result = check(results, SMALL_WEIGHTS_PATH)
    result.name = "brain_small"
    return result
