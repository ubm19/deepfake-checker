"""בדיקות לחיפוש דפוסי ההונאה (find_patterns): תחיליות בעברית, הקבוצות החדשות,
ומשפטים יומיומיים שלא אמורים להחשיד. בלי אינטרנט, בלי מודלים, בלי סרטונים."""
import pytest

from checker.check_content import SCAM_PATTERNS, find_patterns


# --- תחיליות בעברית (ו, ה, ב, ל, מ, ש, כ) ---

@pytest.mark.parametrize("text, group", [
    ("כדאי לשים את הכסף בביטקוין", "קריפטו"),  # ב + ביטקוין
    ("ושהביטקוין יעלה", "קריפטו"),  # ו + ש + ה + ביטקוין
    ("אמרו לי שההשקעה הזאת בטוחה", "כסף והשקעות"),  # ש + ה + השקעה
    ("ולחצו על הקישור למטה", "קישור או קבוצה"),  # ו + לחצו על הקישור
    ("תשלמו בכרטיס אשראי", "בקשת פרטים"),  # ב + כרטיס אשראי
    ("וזכיתם בפרס", "זכייה בפרס או בהגרלה"),  # ו + זכיתם
])
def test_hebrew_prefixes(text, group):
    assert group in find_patterns(text)


def test_keyword_must_be_a_whole_word():
    # "זכית" לא נמצא בתוך "זכיתי", ו-"bitcoin*" לא נמצא באמצע מילה
    assert find_patterns("זכיתי להכיר אותו") == {}
    assert find_patterns("abitcoin") == {}


def test_extra_spaces_and_punctuation_between_words():
    assert "קישור או קבוצה" in find_patterns("לחצו   על\nהקישור!")


def test_star_matches_any_ending():
    assert "כסף והשקעות" in find_patterns("Investments that made me rich")
    assert "הודעה כאילו מהבנק או מהממשלה" in find_patterns("החשבון שלכם נחסם")


def test_curly_apostrophe_and_hebrew_gershayim():
    assert "זכייה בפרס או בהגרלה" in find_patterns("You’ve won!")
    assert "בקשה להעביר כסף" in find_patterns("אני תקועה בחו״ל")


# --- הקבוצות החדשות ---

@pytest.mark.parametrize("group, text", [
    ("הודעה כאילו מהבנק או מהממשלה",
     "שלום, החשבון שלך נחסם בגלל פעילות חשודה בחשבון. יש לעדכן את הפרטים"),
    ("הודעה כאילו מהבנק או מהממשלה", "Your account has been suspended. Verify your account"),
    ("זכייה בפרס או בהגרלה", "מזל טוב! זכית באייפון, רק צריך לשלם דמי משלוח"),
    ("זכייה בפרס או בהגרלה", "Congratulations, you have won! Claim your prize"),
    ("בקשה להעביר כסף", "אהובי, אני תקועה בחו\"ל, תעבירי לי כסף בביט"),
    ("בקשה להעביר כסף", "Please send me money with a gift card"),
    ("המלצה אישית על שיטה או פלטפורמה",
     "כולם שואלים אותי איך הרווחתי. גיליתי שיטה, והפלטפורמה הזאת שינתה לי את החיים"),
    ("המלצה אישית על שיטה או פלטפורמה", "I personally use this platform every day"),
])
def test_new_scam_groups(group, text):
    assert group in find_patterns(text)


def test_typical_celebrity_scam_hits_several_groups():
    text = ("שלום, כולם שואלים אותי איך הרווחתי. הפלטפורמה הזאת לקריפטו נתנה לי תשואה "
            "של פי עשר. הצטרפו עכשיו, הקישור בביו")
    found = find_patterns(text)
    assert {"המלצה אישית על שיטה או פלטפורמה", "קריפטו", "כסף והשקעות", "דחיפות",
            "קישור או קבוצה"} <= set(found)


# --- דיבור יומיומי: לא אמור להחשיד ---

@pytest.mark.parametrize("text", [
    "היה יום יפה בחוף, אכלנו אבטיח",
    "צילמתי את השקיעה מהחוף, היה יפה",  # "השקיעה" (שמש), לא "השקעה"
    "עכשיו אנחנו בדרך הביתה, נדבר מחר",
    "הקבוצה שלנו ניצחה במשחק אתמול, קבוצת כדורגל מעולה",
    "הדירה החדשה עם חדרים מרווחים ומרפסת",  # "מרווחים" זה לא "מ" + "רווחים"
    "הם לחצו על הממשלה להחליט מהר",
    "שלחתי לך את התמונות בוואטסאפ",
    "יש קשר וקישור בין שני הנושאים",
    "מרק היום הוא מרק עדשים",  # לא "מ" + "רק היום"
    "צריך לדחוף את העגלה",  # לא "ל" + "דחוף"
    "הוא עובד כמרפא בעיסוק",
    "החיילים שהצטרפו לגדוד חזרו הביתה",
    "תעביר לי את המלח בבקשה",
    "אני תקוע בחוץ, אין לי מפתח",
    "הוא קנה דירה במיליון שקל",
    "בימים האחרונים ירד גשם",
    "the police opened an investigation",  # "invest" בתוך "investigation"
    "it is a secure and accurate system",  # "cure" בתוך "secure"
    "join me for dinner tonight, I'm busy right now",
    "you won't believe this view",  # "you won" בתוך "you won't"
    "",
    None,
])
def test_everyday_speech_is_not_flagged(text):
    assert find_patterns(text) == {}


# --- כללי ---

def test_find_patterns_is_pure():
    text = "השקיעו עכשיו בביטקוין"
    first = find_patterns(text)
    assert find_patterns(text) == first
    assert text == "השקיעו עכשיו בביטקוין"


def test_every_keyword_is_findable_by_itself():
    """כל מילת מפתח ברשימה באמת נמצאת, כדי שלא תהיה מילה "מתה" בגלל טעות כתיב."""
    for group, keywords in SCAM_PATTERNS.items():
        for keyword in keywords:
            text = keyword.replace("*", "")
            assert group in find_patterns(text), keyword
