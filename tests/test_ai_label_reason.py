"""משימה 41: פוסט ישן עם תווית AI. הסיבה לצבע חייבת להופיע בדוח.

הבאג: בבדיקת המקור, כשהפוסט ישן מ-30 יום, הסיבה הראשונה היא התאריך. השופט לקח מכל בדיקה רק את
הסיבה הראשונה, ולכן בפוסט ישן עם תווית של טיקטוק (או #ai) הסיבה על התווית לא הופיעה בכלל:
- באדום של "תווית של טיקטוק + אורך" הופיע במקומה "...אם מציגים את הסרטון כחדשות של היום, זה הקשר שקרי".
- בצהוב "הסרטון מסומן כ-AI בפוסט עצמו" אף סיבה לא אמרה איזה סימון.
רק הטקסט משתנה: הצבע והכותרת נשארים בדיוק כמו קודם. בלי סרטונים ובלי אינטרנט.
"""
from datetime import date

from checker.check_source import check
from checker.fetch import summarize_info
from checker.judge import RED, YELLOW, decide
from checker.types import CheckResult, Media

TODAY = date(2026, 12, 11)
OLD = "20261001"  # לפני יותר מ-30 יום
TIKTOK = "טיקטוק עצמה"  # מתוך הסיבה של התווית של טיקטוק
HASHTAG = "סימון של AI"  # מתוך הסיבה של תגית כמו #ai
DATE = "01.10.2026"  # מתוך הסיבה על התאריך
LENGTH = CheckResult("fingerprint", 0.6, 0.3, ["הסרטון באורך 10 שניות בדיוק."])


def source(**info):
    """תוצאת בדיקת המקור לפוסט עם המידע הזה (כמו שהוא מגיע מ-yt-dlp)."""
    return check(Media(video_path="x.mp4", workdir="/tmp", post=summarize_info(info)), today=TODAY)


def tiktok(**info):
    return source(dfc_ai_flags={"aigcLabelType": 2}, **info)


def results(src, **extra):
    out = {name: CheckResult(name, None, 0.0, ["אין מידע"]) for name in ("signature", "image", "audio", "content")}
    out["source"] = src
    out.update(extra)
    return out


def without_score_reason(res):
    """אותה תוצאה בדיוק, בלי details["score_reason"]: כמו לפני התיקון."""
    details = {k: v for k, v in res.details.items() if k != "score_reason"}
    return CheckResult(res.name, res.fake_score, res.confidence, list(res.reasons),
                       details=details, error=res.error)


# --- בדיקת המקור ---

def test_old_labeled_post_keeps_the_date_first_and_saves_the_label_reason():
    res = tiktok(title="cat", upload_date=OLD)
    assert DATE in res.reasons[0]  # הסדר לא השתנה: התאריך ראשון (השופט סומך על זה)
    assert TIKTOK in res.details["score_reason"]


def test_hashtag_only_saves_the_hashtag_reason():
    res = source(title="cat #ai", upload_date=OLD)
    assert HASHTAG in res.details["score_reason"] and "#ai" in res.details["score_reason"]


def test_tiktok_label_wins_over_a_hashtag():
    assert TIKTOK in tiktok(title="cat #ai #sora", upload_date=OLD).details["score_reason"]


def test_no_label_no_score_reason():
    assert "score_reason" not in source(title="cat", upload_date=OLD).details
    assert "score_reason" not in source(title="cat").details
    assert "score_reason" not in check(Media(video_path="x.mp4", workdir="/tmp"), today=TODAY).details


# --- השופט ---

def test_red_label_plus_length_on_an_old_post_names_the_label():
    verdict = decide(results(tiktok(title="cat", upload_date=OLD), fingerprint=LENGTH))
    assert verdict.color == RED
    assert any(TIKTOK in r for r in verdict.reasons)
    assert any("10 שניות" in r for r in verdict.reasons)
    # באדום מופיעות רק סיבות שמצביעות על AI, לא "הקשר שקרי" (שמתאים לסרטון אמיתי)
    assert not any("הקשר שקרי" in r for r in verdict.reasons)


def test_yellow_label_on_an_old_post_shows_the_date_and_the_label():
    for src, words in ((tiktok(title="cat", upload_date=OLD), TIKTOK),
                       (source(title="cat #ai", upload_date=OLD), HASHTAG)):
        verdict = decide(results(src))
        assert verdict.color == YELLOW and "מסומן כ-AI" in verdict.headline
        assert DATE in verdict.reasons[0]  # התאריך עדיין ראשון, כמו בכל צהוב של פוסט ישן
        assert words in verdict.reasons[1]
        assert len(verdict.reasons) <= 3


def test_red_watermark_and_brain_with_an_old_hashtag_post_shows_the_hashtag_not_the_date():
    verdict = decide(results(source(title="cat #ai", upload_date=OLD),
                             watermark=CheckResult("watermark", 0.95, 0.9, ["סימן מים של Sora"]),
                             brain=CheckResult("brain", 0.9, 0.5, ["המוח חושד"])))
    assert verdict.color == RED
    assert any(HASHTAG in r for r in verdict.reasons)
    assert not any(DATE in r for r in verdict.reasons)


def test_old_post_without_a_label_is_unchanged():
    verdict = decide(results(source(title="cat", upload_date=OLD),
                             image=CheckResult("image", 0.05, 0.7, ["ניתוח תמונה"])))
    assert verdict.color == YELLOW and DATE in verdict.reasons[0]


def test_colors_and_headlines_do_not_change():
    """התיקון הוא רק בטקסט של הסיבות: אותו צבע ואותה כותרת כמו בלי score_reason."""
    cases = [
        results(tiktok(title="cat", upload_date=OLD), fingerprint=LENGTH),
        results(tiktok(title="cat", upload_date=OLD)),
        results(source(title="cat #ai", upload_date=OLD)),
        results(source(title="cat #ai"), image=CheckResult("image", 0.95, 0.7, ["ניתוח תמונה"])),
        results(source(title="cat #ai", upload_date=OLD), brain=CheckResult("brain", 0.85, 0.5, ["המוח"])),
        results(source(title="cat", upload_date=OLD), image=CheckResult("image", 0.05, 0.7, ["נקי"])),
    ]
    for case in cases:
        before = decide({**case, "source": without_score_reason(case["source"])})
        after = decide(case)
        assert (after.color, after.headline, after.actions) == (before.color, before.headline, before.actions)


def test_odd_details_never_crash_the_judge():
    """details שאינו מילון, או score_reason בלי ציון: השופט ממשיך כרגיל (חוק 1)."""
    odd = CheckResult("source", None, 0.0, ["סיבה רגילה"], details={"score_reason": "לא אמור להופיע"})
    verdict = decide(results(odd))
    assert verdict.color == YELLOW and "לא אמור להופיע" not in verdict.reasons
    broken = CheckResult("image", 0.6, 0.7, ["ניתוח תמונה"])
    broken.details = None
    assert decide(results(tiktok(title="cat"), image=broken)).color == YELLOW
