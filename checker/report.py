"""הדוח בעברית שהמשתמש רואה."""
from .types import Verdict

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
