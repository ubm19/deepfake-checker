"""שכבה 1ב: סימן מים גלוי של כלי AI בתמונות המפתח (למשל "Sora", "Veo", "KlingAI 3.0", "Hailuo AI").

הרבה כלים ליצירת וידאו מוסיפים לסרטון טקסט קטן עם השם שלהם. הבדיקה קוראת את הטקסט שבתמונות (OCR)
ומחפשת את השמות האלה. הקריאה נעשית עם rapidocr (רישיון Apache-2.0): המודלים שלו נמצאים בתוך החבילה,
כך שאין הורדה ואין שירות חיצוני.

הכללים מבוססים על מחקר וניסוי על סרטונים אמיתיים מהכלים (ראו PR):
* סימן מים קטן בפינה הולך לאיבוד בקריאה של כל התמונה, ולכן קוראים גם את 4 הפינות מוגדלות,
  ואת הפינה הימנית התחתונה עם ניגודיות מוגברת (שם Veo שם את הסימן החיוור שלו).
* "Sora" ו-"Veo" הן גם מילים רגילות ("veo" בספרדית = "אני רואה"), ולכן הן נחשבות רק כשהן
  לבד בתיבה, בגודל ובמקום של סימן מים, ובכמה תמונות.

נמצא סימן מים: ראיה חזקה. לא נמצא: "אין מידע" (None), כי קל מאוד לחתוך או למחוק סימן מים.
"""
import re
import time

from .types import CheckResult, Media

REQUIRES = ("rapidocr", "onnxruntime", "cv2")

# כלים שהשם שלהם כמעט לא מופיע בסרטון אמיתי כטקסט קצר. "a[il1]" כי ה-OCR קורא AI גם כ-Al או A1.
STRONG = {
    "Kling AI": r"kling\s*a[il1]",
    "Hailuo AI": r"hailuo",
    "Vidu AI": r"vidu\s*a[il1]",
    "PixVerse": r"pixverse",
    "Luma AI": r"luma\s*a[il1]",
    "Meta AI": r"imagined with a[il1]",
    "可灵AI (Kling)": r"可灵\s*a[il1]",
    "即梦AI (Jimeng)": r"即梦\s*a[il1]",
    "海螺AI (Hailuo)": r"海螺\s*a[il1]",
    "תווית AI סינית": r"^(a[il1]|人工智能)\s*(生成|合成)",  # חובה בחוק בסין על תוכן AI
}
MAX_STRONG_TEXT = 24  # רק תיבה קצרה. כותרת חדשות ארוכה על "Kling AI" היא לא סימן מים
MIN_FRAMES = 2  # הסימן צריך להופיע לפחות ב-2 תמונות
MIN_FRAMES_VEO = 3  # Veo קטן וחיוור, ו-"veo" היא מילה בספרדית, אז דורשים יותר
MIN_OCR_SCORE = 0.8  # מתחת לזה ה-OCR מנחש (למשל כשהוא מנסה לקרוא עברית, שאין לו)
MAX_SIDE = 720  # מקטינים תמונות גדולות: מהיר יותר, ולא פוגע בקריאה

_engine = None


def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR

        _engine = RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False,
                                   "Det.limit_type": "max", "Det.limit_side_len": 1600})
    return _engine


def _read(engine, image) -> list:
    """מחזיר רשימת (טקסט, ציון, (x0, y0, x1, y1)) לכל תיבת טקסט שנמצאה."""
    out = engine(image)
    if not out.txts:
        return []
    items = []
    for text, score, box in zip(out.txts, out.scores, out.boxes):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append((str(text).strip(), float(score), (min(xs), min(ys), max(xs), max(ys))))
    return items


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _corner_mosaic(img, scale=2, fw=0.30, fh=0.22):
    """4 הפינות של התמונה, מוגדלות פי 2, בתמונה אחת (קריאה אחת במקום ארבע)."""
    import cv2
    import numpy as np

    h, w = img.shape[:2]
    cw, ch = int(w * fw), int(h * fh)
    parts = [img[:ch, :cw], img[:ch, w - cw:], img[h - ch:, :cw], img[h - ch:, w - cw:]]
    parts = [cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) for p in parts]
    return np.vstack([np.hstack(parts[:2]), np.hstack(parts[2:])])


def _bottom_right(img, scale=3, fw=0.22, fh=0.12):
    """הפינה הימנית התחתונה, באפור עם ניגודיות מוגברת ומוגדלת פי 3: כך נקרא ה-"Veo" החיוור."""
    import cv2

    h, w = img.shape[:2]
    part = img[h - int(h * fh):, w - int(w * fw):]
    gray = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _looks_like_sora_mark(box, width, height) -> bool:
    """"Sora" נחשב רק בגודל ובמקום של סימן המים: גובה 1.5%-10% מהתמונה, ליד אחד הצדדים."""
    x0, y0, x1, y1 = box
    box_h = (y1 - y0) / height
    cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
    near_side = cx < 0.3 or cx > 0.7
    near_top_or_bottom = cy < 0.2 or cy > 0.8
    return 0.015 <= box_h <= 0.10 and (near_side or near_top_or_bottom)


def find_marks(frame_texts: list) -> dict:
    """הלב של הבדיקה, בלי OCR (קל לבדוק): מקבל לכל תמונה רשימת ממצאים, מחזיר {כלי: מספר תמונות}.

    frame_texts: לכל תמונה רשימה של (pass, text, score, box, width, height),
    כש-pass הוא "full" (כל התמונה), "corners" (הפינות) או "bottom_right" (הפינה הימנית התחתונה).
    """
    counts = {}
    for items in frame_texts:
        found = set()
        for kind, text, score, box, width, height in items:
            if score < MIN_OCR_SCORE:
                continue
            norm = _normalize(text)
            if len(norm) <= MAX_STRONG_TEXT:
                for name, pattern in STRONG.items():
                    if re.search(pattern, norm):
                        found.add(name)
            if text == "Sora" and (kind == "corners" or _looks_like_sora_mark(box, width, height)):
                found.add("Sora")
            if text == "Veo" and kind == "bottom_right":
                found.add("Veo")
        for name in found:
            counts[name] = counts.get(name, 0) + 1
    return {name: n for name, n in counts.items()
            if n >= (MIN_FRAMES_VEO if name == "Veo" else MIN_FRAMES)}


def check(media: Media) -> CheckResult:
    import importlib.util

    missing = [p for p in REQUIRES if importlib.util.find_spec(p) is None]
    if missing:
        return CheckResult("watermark", None, 0.0, ["בדיקת סימן המים לא מותקנת כאן."],
                           error="not installed: " + ", ".join(missing))
    if not media.keyframes:
        return CheckResult("watermark", None, 0.0, ["לא הצלחנו לחלץ תמונות מהסרטון."],
                           error="no keyframes")
    start = time.time()
    try:
        import cv2

        engine = _get_engine()
        frame_texts = []
        for path in media.keyframes:
            img = cv2.imread(path)
            if img is None:
                continue
            h, w = img.shape[:2]
            scale = MAX_SIDE / min(h, w)
            if scale < 1:
                img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]
            items = [("full", t, s, b, w, h) for t, s, b in _read(engine, img)]
            items += [("corners", t, s, b, w, h) for t, s, b in _read(engine, _corner_mosaic(img))]
            items += [("bottom_right", t, s, b, w, h) for t, s, b in _read(engine, _bottom_right(img))]
            frame_texts.append(items)
    except Exception as exc:
        return CheckResult("watermark", None, 0.0, ["לא הצלחנו לקרוא טקסט מהתמונות הפעם."],
                           error=f"{type(exc).__name__}: {exc}"[:300])

    marks = find_marks(frame_texts)
    details = {"marks": marks, "frames": len(frame_texts), "seconds": round(time.time() - start, 1)}
    if not marks:
        return CheckResult("watermark", None, 0.0,
                           ["לא מצאנו סימן מים של כלי AI. זה לא אומר שהסרטון אמיתי: קל לחתוך סימן מים."],
                           details=details)
    name, frames = max(marks.items(), key=lambda kv: kv[1])
    return CheckResult("watermark", 0.95, 0.9,
                       [f"בסרטון מופיע סימן המים של {name}, כלי ליצירת סרטונים ב-AI "
                        f"(ב-{frames} מתוך {len(frame_texts)} תמונות)."],
                       details=details)
