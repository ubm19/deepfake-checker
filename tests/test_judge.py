"""בדיקות אוטומטיות: רצות בלי סרטונים, בלי מפתחות ובלי אינטרנט.

GitHub Actions מריץ אותן על כל שינוי. אם סוכן שובר משהו, הן נכשלות.
להרצה במחשב:  pytest -q tests
"""
from checker.check_content import find_patterns
from checker.judge import GREEN, RED, YELLOW, decide
from checker.report import to_markdown
from checker.types import CheckResult


def r(name, score, reason="סיבה", confidence=0.7):
    return CheckResult(name, score, confidence, [reason])


def results(**scores):
    out = {name: r(name, None, "אין מידע", 0.0)
           for name in ("signature", "source", "image", "audio", "content")}
    for name, score in scores.items():
        out[name] = r(name, score)
    return out


def test_ai_signature_is_red():
    assert decide(results(signature=0.95)).color == RED


def test_strong_image_is_red():
    assert decide(results(image=0.92)).color == RED


def test_strong_audio_is_red():
    assert decide(results(audio=0.9)).color == RED


def test_medium_image_is_yellow():
    assert decide(results(image=0.6)).color == YELLOW


def test_scam_content_alone_is_yellow_not_red():
    # תוכן של הונאה בלי ראיה לזיוף: חשוד, אבל לא אדום
    assert decide(results(content=0.8)).color == YELLOW


def test_clean_image_is_green():
    assert decide(results(image=0.05, content=0.1)).color == GREEN


def test_clean_image_with_scam_text_is_not_green():
    assert decide(results(image=0.05, content=0.8)).color != GREEN


def test_no_information_is_yellow_never_green_or_red():
    # בלי מפתחות ובלי חתימה אסור לתת תשובה בטוחה
    assert decide(results()).color == YELLOW


def test_red_with_scam_mentions_scam():
    verdict = decide(results(image=0.95, content=0.8))
    assert verdict.color == RED
    assert "הונאה" in verdict.headline


def test_at_most_three_reasons():
    assert len(decide(results(image=0.9, audio=0.9, content=0.8, signature=0.95)).reasons) <= 3


def test_every_verdict_has_actions():
    for scores in ({}, {"image": 0.95}, {"image": 0.05}):
        assert decide(results(**scores)).actions


def test_report_is_hebrew_markdown():
    md = to_markdown(decide(results(image=0.95)))
    assert "אדום" in md and "מה לעשות" in md


def test_scam_patterns_hebrew():
    text = "השקיעו עכשיו בביטקוין ותקבלו תשואה של פי עשר, לחצו על הקישור"
    found = find_patterns(text)
    assert {"כסף והשקעות", "קריפטו", "דחיפות", "קישור או קבוצה"} <= set(found)


def test_scam_patterns_innocent_text():
    assert find_patterns("היה יום יפה בחוף, אכלנו אבטיח") == {}


def test_red_lists_only_reasons_that_point_to_fake():
    res = results(image=0.95)
    res["signature"] = r("signature", None, "אין חתימה")
    res["source"] = r("source", None, "חפשו את תמונות המפתח")
    verdict = decide(res)
    assert verdict.color == RED
    assert all("אין חתימה" not in x and "חפשו" not in x for x in verdict.reasons)


def test_red_without_scam_does_not_say_call_the_person():
    verdict = decide(results(image=0.95, content=0.1))
    assert not any("להתקשר" in a for a in verdict.actions)
    assert any("AI" in a for a in verdict.actions)


def test_red_with_scam_warns_about_money_and_calling():
    actions = " ".join(decide(results(image=0.95, content=0.8)).actions)
    assert "להתקשר" in actions and "כסף" in actions


def test_yellow_with_scam_warns_about_links():
    verdict = decide(results(content=0.8))
    assert verdict.color == YELLOW
    assert any("קישורים" in a for a in verdict.actions)


def test_report_names_skipped_checks_in_hebrew():
    res = results(image=0.95)
    res["audio"] = CheckResult("audio", None, 0.0, ["לא פעיל"], error="not implemented")
    md = to_markdown(decide(res), res)
    assert "ניתוח קול" in md and "audio" not in md
