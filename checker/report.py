"""הדוח בעברית שהמשתמש רואה."""
from .fetch import FetchError
from .preprocess import NotAVideoError
from .types import Verdict

# ההודעות כשהבדיקה עצמה נכשלה (ולא כשהסרטון נבדק וקיבל צבע)
MISSING_FILE = "⚠️ לא מצאנו את הקובץ שהעליתם. נסו להעלות אותו שוב."
UNEXPECTED = ("⚠️ משהו השתבש אצלנו בזמן הבדיקה. זו תקלה שלנו, לא סימן שהסרטון מזויף. "
              "נסו שוב בעוד דקה.")

# ההודעות כשלא ברור מה לבדוק (ראו input_problem)
NO_INPUT = "הדביקו קישור לסרטון ולחצו **בדוק**."
BOTH_INPUTS = ("⚠️ יש כאן גם קישור וגם קובץ שהעליתם, ולא ברור איזה מהם לבדוק. "
               "מחקו את אחד מהם ולחצו שוב **בדוק**.")

ICONS = {"אדום": "🔴", "צהוב": "🟡", "ירוק": "🟢"}

CHECK_NAMES = {
    "signature": "חתימה דיגיטלית",
    "source": "מקור והקשר",
    "image": "ניתוח תמונה",
    "audio": "ניתוח קול",
    "content": "ניתוח תוכן",
    "smaug": "גלאי AI מקומי",
    "watermark": "סימן מים",
    "fingerprint": "טביעת אצבע של הקובץ",
    "motion": "ניתוח תנועה",
    "color": "ניתוח צבע ואור",
    "voice": "ניתוח קול (מתמטי)",
    "noise": "רעש המצלמה (מתמטי)",
    "brain": "המוח",
    "brain_small": "המוח הקטן",
    "brain_clean": "מדד הניקיון",
}


def to_markdown(verdict: Verdict, results: dict = None) -> str:
    lines = [f"## {ICONS.get(verdict.color, '')} {verdict.color}: {verdict.headline}", ""]
    if verdict.reasons:
        lines.append("**למה:**")
        lines += [f"{i}. {r}" for i, r in enumerate(verdict.reasons, 1)]
        lines.append("")
    if verdict.actions:
        lines.append("**מה לעשות עכשיו:**")
        lines += [f"- {a}" for a in verdict.actions]
        lines.append("")
    lines.append("_זו הערכה אוטומטית ולא פסק דין, וגם גלאים טועים. הסרטון נמחק מהשרת בסוף הבדיקה._")

    if results:
        missing = [CHECK_NAMES.get(r.name, r.name) for r in results.values() if r.error]
        if missing:
            lines.append("")
            lines.append(f"<sub>בדיקות שלא רצו הפעם: {', '.join(missing)}</sub>")
    return "\n".join(lines)


def input_problem(url, video_path):
    """הודעה בעברית כשלא ברור מה לבדוק, או None כשיש בדיוק דבר אחד: קישור או קובץ.

    הבאג שזה מתקן: התיבות באפליקציה שומרות את מה שהיה בהן. מי שבדק קישור, ואחר כך העלה קובץ
    (למשל סרטון מוואטסאפ) ולחץ "בדוק", קיבל שוב את התשובה של הקישור הישן, וחשב שזו התשובה
    על הקובץ. לכן כשיש גם קישור וגם קובץ לא מנחשים: מבקשים למחוק אחד מהם.
    (app.py גם מוחק לבד את הקישור כשמעלים קובץ, ואת הקובץ כשמדביקים קישור. זו רשת ביטחון.)
    """
    has_url = bool((url or "").strip())  # תיבה עם רווחים בלבד = אין קישור
    if has_url and video_path:
        return BOTH_INPUTS
    if not has_url and not video_path:
        return NO_INPUT
    return None


def error_markdown(exc: BaseException) -> str:
    """ההודעה למשתמש כשהבדיקה נכשלה. תמיד בעברית פשוטה (חוק 2 ב-AGENTS.md).

    FetchError (ראו fetch.friendly_error) ו-NotAVideoError (ראו preprocess.NOT_A_VIDEO) כבר כתובות
    בעברית, אז מציגים אותן כמו שהן.
    כל שגיאה אחרת היא טכנית, לרוב באנגלית, ולפעמים עם נתיב של קובץ בשרת. את הטקסט שלה
    לא מראים למשתמש: app.py כותב אותו ללוג של השרת, בשביל מי שמתקן את התקלה.
    """
    if isinstance(exc, (FetchError, NotAVideoError)):
        return f"⚠️ {exc}"
    if isinstance(exc, FileNotFoundError):  # למשל קובץ שהועלה ונמחק לפני שהבדיקה התחילה
        return MISSING_FILE
    return UNEXPECTED
