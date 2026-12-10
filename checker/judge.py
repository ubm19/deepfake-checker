"""השופט: משקלל את חמש הבדיקות לרמזור.

העיקרון: אדום רק על ראיה חזקה. סימון של סרטון אמיתי כמזויף פוגע באנשים,
ולכן כשאין ראיות חזקות התשובה היא צהוב עם הסבר.
הספים כאן הם ניחוש ראשון: מכיילים אותם לפי run_tests.py (משימה 4 ב-TASKS.md).
"""
from .types import CheckResult, Verdict

RED = "אדום"
YELLOW = "צהוב"
GREEN = "ירוק"

STRONG = 0.85  # מעל זה: ראיה חזקה
MEDIUM = 0.5  # מעל זה: חשד
SCAM = 0.6  # ציון תוכן שממנו מדליקים צהוב
LOW = 0.2  # מתחת לזה: אין סימנים

# המוח (checker/brain.py, נוסחה שלנו בלי מודל): מעל הסף הזה הסרטון לפחות צהוב "חשוד".
# לבד הוא אף פעם לא מדליק אדום (רק יחד עם סימן מים, ראו WATERMARK). הוא החליף את Smaug
# (מודל של 900MB), כי
# בסבבים 5 ו-6, כשכל סבב נבדק במוח שננעל לפניו, הוא תפס יותר זיופים:
#   המוח מעל 80%: 11 מתוך 18 זיופים, ו-1 מתוך 25 אמיתיים.
#   Smaug מעל 90%: 6 מתוך 18 זיופים, ו-0 מתוך 25 אמיתיים.
# בסבבים 1 עד 7 Smaug סימן 7 מתוך 120 סרטונים אמיתיים (גם קטע אמיתי של חדשות 12).
# אחרי ההחלפה, סבב 7 היה מבחן נקי שלישי. בסבבים 5 עד 7 יחד (34 זיופים, 46 אמיתיים):
#   המוח מעל 80%: 15 זיופים, 3 אמיתיים (AUC 0.82). Smaug מעל 90%: 9 זיופים, 5 אמיתיים (AUC 0.63).
# זה מספיק כדי למנוע ירוק ולבקש לבדוק, לא כדי להאשים.
BRAIN = 0.8

# סימן מים גלוי של כלי AI (check_watermark, נותן 0.95 כשהוא מוצא). נמדד על 59 סרטונים:
# נמצא ב-7 מתוך 26 זיופים, ו-0 מתוך 33 סרטונים אמיתיים. לבד: לפחות צהוב "חשוד".
# יחד עם עוד גלאי שחושד (המוח מעל BRAIN, או Sightengine מעל MEDIUM): אדום. סימן המים הוא קריאת
# טקסט בתמונה, והמוח לא משתמש בו, אז אלה שני סימנים שונים. (עד דצמבר 2026 Smaug היה כאן במקום
# המוח.) בכל 7 הסבבים סימן מים נמצא ב-7 זיופים ובאף סרטון אמיתי.
# ככה אדום תמיד דורש שני סימנים שונים. במדידה: 4 זיופים, 0 סרטונים אמיתיים.
WATERMARK = 0.9

# טביעת האצבע של הקובץ (check_fingerprint, בלי מודל): בעיקר סרטון באורך שכלי AI מייצרים
# (למשל 8 או 10 שניות בדיוק). כל רמז נותן לפחות 0.6. לבד: לפחות צהוב "חשוד", אף פעם לא אדום.
# נמדד פעמיים, וחשוב מזה: אומת על סרטונים שלא ראינו כשבנינו את הכלל (PR #12, #15):
#   גילוי (58 סרטונים): תפס 9 מתוך 25 זיופים, סימן בטעות 1 מתוך 33 אמיתיים.
#   אימות (46 סרטונים חדשים): תפס 9 מתוך 20 זיופים, סימן בטעות 0 מתוך 26 אמיתיים.
#   סבב 3 (35 סרטונים חדשים נוספים, PR #24): תפס 5 מתוך 17 זיופים, סימן בטעות 3 מתוך 18 אמיתיים
#   (קטעי חדשות שנחתכו בדיוק ל-8 או 10 שניות). בסך הכול: 4 מתוך 77 אמיתיים. לכן רק צהוב.
#   סבב 4 (32 סרטונים חדשים, PR #26): תפס 12 מתוך 15 זיופים, ו-0 מתוך 17 אמיתיים.
#   (אבל רוב האמיתיים בסבב הזה מ-X וארוכים יותר, אז הסבב הזה קל לטביעת האצבע.)
# זה מספיק כדי למנוע ירוק, לא כדי להאשים: סרטון אמיתי שנחתך ל-10 שניות יקבל רמז בטעות.
FINGERPRINT = 0.6

# תווית ה-AI של טיקטוק (tiktok_label.py) **יחד עם** טביעת האצבע: אדום. שני סימנים שונים ועצמאיים,
# בלי שום מודל: טיקטוק (היוצר או המערכות שלה) אומרת "AI", וגם האורך הוא אורך של כלי AI.
# נמדד על 104 סרטונים (PR #20): התווית הופיעה ב-8 מתוך 13 זיופים מטיקטוק ובאף סרטון אמיתי
# (0 מתוך 19 מטיקטוק, 0 מתוך 59 בסך הכול). עם טביעת האצבע: 6 זיופים, מהם 4 שהיו עד עכשיו צהובים.
# סבב 3 (סרטונים שהכלל לא נבנה עליהם, PR #24): התווית ב-6 מתוך 9 זיופים מטיקטוק, ופעם אחת בטעות
# על סרטון אמיתי (AFP אימתה אותו). הכלל הדליק אדום ל-3 זיופים, ולאף סרטון אמיתי: לסרטון עם
# התווית השגויה לא היה אורך של כלי AI. בדיוק בגלל זה אדום דורש שני סימנים.
# סבב 4 (PR #26): התווית ב-4 מתוך 8 זיופים מטיקטוק ו-0 מתוך 6 אמיתיים. הכלל: אדום ל-4 זיופים, 0 אמיתיים.
# סבב 5 (PR #31): אדום ל-2 מתוך 8 זיופים, ו-0 מתוך 12 אמיתיים.
# סבב 6 (PR #33): אדום ל-3 מתוך 10 זיופים, ו-0 מתוך 13 אמיתיים.
# סבב 7 (PR #41, כולל 20 קטעים אמיתיים מחשבונות החדשות בעברית): אדום ל-2 מתוך 16 זיופים, ו-0 מתוך 21 אמיתיים.
# סבב 8: אדום ל-1 מתוך 16 זיופים, ו-0 מתוך 14 אמיתיים.
# בכל שמונת הסבבים יחד: 24 מתוך 128 זיופים אדומים, ו-0 מתוך 154 סרטונים אמיתיים.
# כמו בסימן המים: אדום תמיד דורש שני סימנים שונים. תווית לבד או אורך לבד = צהוב.

# בקובץ של קול בלבד אין תמונות מפתח, אז ההמלצה הזו יורדת (check_source מסמן no_picture, ראו decide)
KEYFRAME_ACTION = "לחפש את תמונות המפתח בחיפוש תמונות הפוך."

ACTIONS = {
    RED: [
        "לא להעביר הלאה כאילו זה אמיתי.",
        "אם משתפים, לציין שהסרטון נוצר ב-AI.",
    ],
    YELLOW: [
        "לא להעביר הלאה לפני שבודקים.",
        "לחפש את הנושא באתר חדשות אמין.",
        KEYFRAME_ACTION,
        "גלאי AI, גם שלנו, טועים לפעמים. חשד הוא לא הוכחה.",
    ],
    GREEN: [
        "עדיין כדאי לבדוק מתי ואיפה צולם, כי גם סרטון אמיתי יכול להיות מוצא מהקשרו.",
        "\"לא מצאנו סימנים\" זה לא אישור שהסרטון אמיתי. גלאים טועים לשני הכיוונים.",
    ],
}

# "דיבידנד השקרן": כשאין שום ראיה, הסכנה היא לא רק להאמין לזיוף, אלא גם לפסול סרטון אמיתי
# בטענה ש"זה AI". זה קרה במרץ 2026 בגוף בדיקת העובדות של ממשלת מקסיקו: הוא פסל סרטון אמיתי
# בגלל גלאי AI, ואחר כך התנצל. לכן בצהוב של "אין ראיות" ההמלצה האחרונה היא זו.
NO_EVIDENCE_ACTION = "גם הטענה \"זה נוצר ב-AI\" צריכה הוכחה. לפעמים פוסלים בטעות סרטון אמיתי."

# נוסף רק כשבדיקת התוכן מצאה דפוסי הונאה (כסף, קישור, דחיפות וכו')
SCAM_ACTIONS = [
    "לא ללחוץ על קישורים, לא למלא פרטים ולא להעביר כסף.",
    "אם נראה שמדובר במישהו שאתם מכירים, להתקשר אליו ישירות ולשאול.",
]


def _actions(color: str, scam: bool, no_evidence: bool = False) -> list:
    if no_evidence and not scam:
        return ACTIONS[YELLOW][:-1] + [NO_EVIDENCE_ACTION]
    if not scam:
        return list(ACTIONS[color])
    if color == RED:
        return ["לא להעביר הלאה."] + SCAM_ACTIONS
    return [ACTIONS[color][0]] + SCAM_ACTIONS + ACTIONS[color][1:]


def _score(results: dict, name: str):
    res = results.get(name)
    return None if res is None else res.fake_score


def _top_reasons(results: dict, limit: int = 3, min_score: float = None) -> list:
    """הסיבות של הבדיקות שהכי בטוחות בעצמן, קודם.

    min_score: אם נתון, רק סיבות של בדיקות שהציון שלהן לפחות כזה (כדי שבאדום
    יופיעו רק הסיבות שמצביעות על זיוף, ולא "אין חתימה" וכדומה).
    """
    ranked = []
    for res in results.values():
        if not isinstance(res, CheckResult) or not res.reasons:
            continue
        if min_score is not None and (res.fake_score is None or res.fake_score < min_score):
            continue
        strength = 0.0 if res.fake_score is None else abs(res.fake_score - 0.5) * 2 * res.confidence
        # הסיבה שמסבירה את הציון. בדרך כלל זו הראשונה, אבל בבדיקת המקור, בפוסט ישן עם תווית AI,
        # הראשונה היא התאריך ("אם מציגים את הסרטון כחדשות של היום, זה הקשר שקרי"), והציון בא מהתווית.
        # לכן check_source שומר את הסיבה של הציון ב-details["score_reason"] (משימה 41).
        details = res.details if isinstance(res.details, dict) else {}
        text = details.get("score_reason") if res.fake_score is not None else None
        ranked.append((strength, res.error is None, text or res.reasons[0]))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    reasons = []
    for _strength, _ok, text in ranked:
        if text not in reasons:
            reasons.append(text)
        if len(reasons) == limit:
            break
    return reasons


def decide(results: dict) -> Verdict:
    sig = _score(results, "signature")
    src = _score(results, "source")  # סימון AI בפוסט עצמו (#ai וכו')
    img = _score(results, "image")
    aud = _score(results, "audio")
    con = _score(results, "content")
    brn = _score(results, "brain")
    wm = _score(results, "watermark")
    fp = _score(results, "fingerprint")
    scam = con is not None and con >= SCAM
    source = results.get("source")
    old_post = bool(source and source.details.get("old_post"))
    ai_label = src is not None and src >= SCAM
    brain_suspects = brn is not None and brn >= BRAIN  # רק צהוב, לא אדום (ראו BRAIN למעלה)
    watermark = wm is not None and wm >= WATERMARK
    detector_suspects = brain_suspects or (img is not None and img >= MEDIUM)
    file_hint = fp is not None and fp >= FINGERPRINT  # לבד רק צהוב (ראו FINGERPRINT למעלה)
    platform_label = bool(source and source.details.get("platform_ai_flags"))  # תווית של טיקטוק

    lead = []  # סיבה שחייבת להופיע ראשונה, כי בגללה נבחר הצבע
    no_evidence = False  # צהוב כי אין ראיות לשום כיוון (ולא כי משהו חשוד)
    if sig is not None and sig >= 0.9:
        color, headline = RED, "כנראה נוצר ב-AI: בקובץ יש חתימה שאומרת זאת."
    elif watermark and detector_suspects:
        color, headline = RED, "כנראה נוצר ב-AI: יש בו סימן מים של כלי AI, וגם גלאי AI חושד בו."
    elif platform_label and file_hint:
        color, headline = RED, "כנראה נוצר ב-AI: טיקטוק מסמנת אותו כ-AI, וגם האורך שלו הוא אורך של כלי AI."
    elif (img is not None and img >= STRONG) or (aud is not None and aud >= STRONG):
        color, headline = RED, "כנראה מזויף."
    elif watermark:
        color, headline = YELLOW, "חשוד: בסרטון מופיע סימן מים של כלי ליצירת סרטונים ב-AI."
    elif ((img is not None and img >= MEDIUM) or (aud is not None and aud >= MEDIUM)
          or scam):
        color, headline = YELLOW, "חשוד. כדאי לבדוק לפני שמאמינים או מעבירים הלאה."
    elif ai_label:
        color, headline = YELLOW, "הסרטון מסומן כ-AI בפוסט עצמו."  # תגית #ai או תווית של הפלטפורמה
    elif file_hint:
        color, headline = YELLOW, "חשוד: בפרטים הטכניים של הקובץ יש סימן שמתאים לכלי AI."
        lead = results["fingerprint"].reasons[:1]  # ההסבר (למשל "באורך 10 שניות בדיוק") יופיע ראשון
    elif brain_suspects:
        color, headline = YELLOW, "חשוד: הניתוח המתמטי שלנו מצא סימנים שמתאימים ל-AI."
        lead = results["brain"].reasons[:1]
    elif img is not None and img < LOW and (aud is None or aud < MEDIUM) and (con is None or con < 0.4):
        color, headline = GREEN, "לא מצאנו סימנים לזיוף."
    else:
        color, headline = YELLOW, "לא בטוח. לא מצאנו ראיות חזקות לכאן או לכאן."
        no_evidence = True

    if color == RED and scam:
        headline = "כנראה מזויף, ונראה כמו ניסיון הונאה."
    elif color == GREEN and scam:  # לא אמור לקרות לפי הכללים, אבל ליתר ביטחון
        color, headline = YELLOW, "לא מצאנו סימני AI, אבל התוכן נראה כמו הונאה."
    elif color == GREEN and old_post:
        # סרטון אמיתי וישן שמופץ כחדשות של היום: הסכנה היא ההקשר, לא הזיוף
        color, headline = YELLOW, "לא מצאנו סימני AI, אבל הסרטון ישן. בדקו שלא מציגים אותו כחדשות של היום."

    reasons = _top_reasons(results, min_score=MEDIUM) if color == RED else []
    if not reasons:
        reasons = _top_reasons(results)
    if lead:
        reasons = lead + [r for r in reasons if r not in lead][:2]
    if old_post and color != RED:
        first = source.reasons[0]  # הסיבה על התאריך תמיד ראשונה ב-check_source
        reasons = [first] + [r for r in reasons if r != first][:2]

    actions = _actions(color, scam, no_evidence and color == YELLOW)
    if source is not None and source.details.get("no_picture"):
        actions = [a for a in actions if a != KEYFRAME_ACTION]  # קול בלבד: אין תמונות לחפש
    return Verdict(color=color, headline=headline, reasons=reasons, actions=actions)
