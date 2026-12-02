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


# --- הגלאי המקומי (smaug): יכול להדליק רק צהוב, אף פעם לא אדום לבד ---

def with_local(score, **scores):
    res = results(**scores)
    res["smaug"] = r("smaug", score, "גלאי AI נוסף", confidence=0.5)
    return res


def test_local_detector_blocks_green():
    # בלי הגלאי המקומי זה היה ירוק (התמונה נקייה). עכשיו: צהוב "חשוד"
    assert decide(results(image=0.05, content=0.1)).color == GREEN
    verdict = decide(with_local(0.95, image=0.05, content=0.1))
    assert verdict.color == YELLOW and verdict.headline.startswith("חשוד")


def test_local_detector_alone_is_never_red():
    assert decide(with_local(1.0)).color == YELLOW
    assert decide(with_local(1.0, image=0.4)).color == YELLOW
    assert decide(with_local(1.0, image=0.1, content=0.1)).color == YELLOW


def test_low_local_score_changes_nothing():
    assert decide(with_local(0.5, image=0.05, content=0.1)).color == GREEN
    assert decide(with_local(0.1, image=0.9)).color == RED  # אדום עדיין רק מהבדיקות הקודמות


def test_local_detector_without_answer_changes_nothing():
    res = with_local(None, image=0.05, content=0.1)
    assert decide(res).color == GREEN


# --- סימן מים של כלי AI: לבד צהוב, עם עוד גלאי שחושד אדום ---

def with_watermark(local=None, **scores):
    res = with_local(local, **scores)
    res["watermark"] = r("watermark", 0.95, "בסרטון מופיע סימן המים של Sora", confidence=0.9)
    return res


def test_watermark_alone_is_yellow():
    verdict = decide(with_watermark(image=0.05, content=0.1))  # בלי הסימן זה היה ירוק
    assert verdict.color == YELLOW and "סימן מים" in verdict.headline
    assert decide(with_watermark()).color == YELLOW  # גם בלי Sightengine בכלל


def test_watermark_with_another_detector_is_red():
    verdict = decide(with_watermark(local=0.95))
    assert verdict.color == RED and "סימן מים" in verdict.headline
    assert any("Sora" in reason for reason in verdict.reasons)
    assert decide(with_watermark(image=0.6)).color == RED


def test_red_always_needs_two_different_signals():
    assert decide(with_local(0.99)).color == YELLOW  # Smaug לבד
    assert decide(with_watermark(local=0.5, image=0.3)).color == YELLOW  # סימן מים + גלאים שלא חושדים


def test_no_evidence_warns_against_dismissing_real_videos():
    """"דיבידנד השקרן": כשאין ראיות, מזכירים שגם "זה AI" היא טענה שצריכה הוכחה."""
    verdict = decide(results())
    assert verdict.color == YELLOW and verdict.headline.startswith("לא בטוח")
    assert "פוסלים בטעות סרטון אמיתי" in verdict.actions[-1]
    assert not any("חשד הוא לא הוכחה" in a for a in verdict.actions)  # כאן אין חשד בכלל


def test_suspicious_yellow_reminds_that_detectors_err():
    verdict = decide(results(image=0.6))
    assert verdict.color == YELLOW and verdict.headline.startswith("חשוד")
    assert "חשד הוא לא הוכחה" in verdict.actions[-1]
    assert not any("פוסלים בטעות" in a for a in verdict.actions)


def test_green_is_not_a_certificate():
    verdict = decide(results(image=0.05))
    assert verdict.color == GREEN
    assert any("לא אישור" in a for a in verdict.actions)


def test_red_actions_unchanged_and_report_footer():
    verdict = decide(results(image=0.95))
    assert verdict.color == RED
    assert not any("טועים" in a for a in verdict.actions)  # באדום יש שני סימנים; לא מבלבלים
    assert "גם גלאים טועים" in to_markdown(verdict)


def test_no_evidence_with_scam_keeps_the_scam_actions():
    verdict = decide(results(content=0.6))
    assert any("קישורים" in a for a in verdict.actions)
