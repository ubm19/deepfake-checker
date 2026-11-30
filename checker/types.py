"""החוזה של כל הבדיקות.

כל מודול בדיקה מקבל Media ומחזיר CheckResult, ולעולם לא זורק שגיאה החוצה.
כך אפשר לבנות כל מודול בנפרד (או לתת לסוכן לבנות אותו) בלי לשבור את השאר.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Media:
    """הסרטון אחרי עיבוד מקדים (ראו preprocess.py)."""
    video_path: str
    workdir: str
    keyframes: list = field(default_factory=list)  # נתיבי תמונות מפתח (jpg)
    audio_path: Optional[str] = None  # קובץ wav מונו 16kHz, או None אם אין קול
    duration: Optional[float] = None  # אורך בשניות
    metadata: dict = field(default_factory=dict)  # הפלט של ffprobe
    post: dict = field(default_factory=dict)  # מידע על הפוסט, כשהסרטון הגיע מקישור (תאריך, כותרת, חשבון)


@dataclass
class CheckResult:
    """תוצאה אחידה לכל בדיקה."""
    name: str  # signature / source / image / audio / content
    fake_score: Optional[float]  # 0 = נראה אמיתי, 1 = נראה מזויף, None = אין מידע
    confidence: float = 0.0  # 0 עד 1: כמה לסמוך על הציון
    reasons: list = field(default_factory=list)  # הסברים קצרים בעברית, למשתמש
    details: dict = field(default_factory=dict)  # מידע טכני, לא מוצג למשתמש
    error: Optional[str] = None  # אם הבדיקה לא רצה, למה


@dataclass
class Verdict:
    """ההחלטה של השופט."""
    color: str  # "אדום" / "צהוב" / "ירוק"
    headline: str
    reasons: list = field(default_factory=list)  # עד 3 סיבות
    actions: list = field(default_factory=list)  # מה לעשות עכשיו
