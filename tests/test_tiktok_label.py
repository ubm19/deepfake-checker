"""בדיקות לתווית ה-AI של טיקטוק (checker/tiktok_label.py). בלי אינטרנט: נתוני פוסט לדוגמה."""
import pytest

from checker import tiktok_label as tl
from checker.check_source import check
from checker.fetch import summarize_info
from checker.judge import RED, YELLOW, decide
from checker.types import CheckResult, Media

# נתונים בצורה דומה למה שהדף של טיקטוק מחזיר (מקוצר מאוד)
ITEM = {"id": "1", "desc": "cute cat", "stats": {"playCount": 10},
        "aigcLabelType": 2, "moderationAigcLabelType": 0, "aigcDescription": ""}


def test_find_ai_flags_anywhere_but_not_zeros():
    assert tl.find_ai_flags({"itemInfo": {"itemStruct": ITEM}}) == {"aigcLabelType": 2}
    assert tl.find_ai_flags({"aigc_info": {"aigc_label_type": 1, "created_by_ai": True}}) == {
        "aigc_label_type": 1, "created_by_ai": True}
    assert tl.find_ai_flags([{"x": 1}, {"IsAigc": True}]) == {"IsAigc": True}
    assert tl.find_ai_flags({"aigcLabelType": 0, "isAigc": False, "aigc_label_type": "0"}) == {}
    assert tl.find_ai_flags(None) == {} and tl.find_ai_flags("text") == {}


def test_find_ai_flags_stops_at_max_depth():
    deep = {"aigcLabelType": 1}
    for _ in range(tl.MAX_DEPTH + 2):
        deep = {"next": deep}
    assert tl.find_ai_flags(deep) == {}


def test_description_alone_is_not_a_label():
    assert tl.has_ai_label({"aigcLabelType": 2})
    assert not tl.has_ai_label({"aigcDescription": "AI-generated"})
    assert not tl.has_ai_label({})


def test_wrap_adds_flags_and_keeps_the_original_result():
    class Extractor:
        def _parse_aweme_video_web(self, aweme_detail, url, video_id):
            return {"id": video_id, "title": aweme_detail["desc"]}

    tl._wrap(Extractor, "_parse_aweme_video_web")
    tl._wrap(Extractor, "_parse_aweme_video_web")  # פעמיים לא עוטף פעמיים
    info = Extractor()._parse_aweme_video_web(ITEM, "u", "1")
    assert info == {"id": "1", "title": "cute cat", "dfc_ai_flags": {"aigcLabelType": 2}}
    plain = Extractor()._parse_aweme_video_web({"desc": "no label"}, "u", "2")
    assert "dfc_ai_flags" not in plain
    tl._wrap(Extractor, "no_such_method")  # פונקציה שלא קיימת: לא עושה כלום


def test_install_on_real_yt_dlp():
    pytest.importorskip("yt_dlp")  # ב-GitHub Actions אין yt-dlp, אז מדלגים
    from yt_dlp.extractor.tiktok import TikTokBaseIE

    assert tl.install() is True and tl.install() is True
    assert getattr(TikTokBaseIE._parse_aweme_video_web, "_dfc_wrapped", False)


def test_summarize_info_keeps_the_label():
    post = summarize_info({"title": "cat", "dfc_ai_flags": {"aigcLabelType": 2}})
    assert post["platform_ai_label"] is True and post["platform_ai_flags"] == {"aigcLabelType": "2"}
    assert "platform_ai_label" not in summarize_info({"title": "cat"})


def _base(source):
    out = {name: CheckResult(name, None, 0.0, ["אין מידע"]) for name in ("signature", "image", "audio", "content")}
    out["source"] = source
    return out


def test_platform_label_is_yellow_with_its_reason_never_red():
    post = summarize_info({"title": "cat", "dfc_ai_flags": {"aigcLabelType": 2}})
    res = check(Media(video_path="x.mp4", workdir="/tmp", post=post))
    assert res.fake_score >= 0.6 and "טיקטוק עצמה" in res.reasons[0]
    verdict = decide(_base(res))
    assert verdict.color == YELLOW and "מסומן כ-AI" in verdict.headline
    assert decide({**_base(res), "image": CheckResult("image", 0.3, 0.7, ["נקי"])}).color != RED


def test_no_label_changes_nothing():
    res = check(Media(video_path="x.mp4", workdir="/tmp", post=summarize_info({"title": "cat"})))
    assert res.fake_score is None and "platform_ai_flags" not in res.details


def test_run_tests_shows_the_label():
    import run_tests

    post = summarize_info({"title": "cat", "dfc_ai_flags": {"aigcLabelType": 2}})
    res = check(Media(video_path="x.mp4", workdir="/tmp", post=post))
    cols = run_tests.score_columns({"source": res})
    assert cols["platform_ai_flags"] == "aigcLabelType=2"
    assert "תווית AI של טיקטוק: aigcLabelType=2" in run_tests.scores_line(cols)
    assert run_tests.score_columns(None)["platform_ai_flags"] == ""


def _labeled(duration_hint: bool):
    """תוצאות עם תווית של טיקטוק, ועם או בלי רמז אורך מטביעת האצבע."""
    post = summarize_info({"title": "cat", "dfc_ai_flags": {"moderationAigcLabelType": 1}})
    out = _base(check(Media(video_path="x.mp4", workdir="/tmp", post=post)))
    if duration_hint:
        out["fingerprint"] = CheckResult("fingerprint", 0.6, 0.3, ["הסרטון באורך 10 שניות בדיוק."])
    return out


def test_label_plus_length_is_red_with_both_reasons():
    verdict = decide(_labeled(duration_hint=True))
    assert verdict.color == RED and "טיקטוק" in verdict.headline and "אורך" in verdict.headline
    assert any("טיקטוק עצמה" in r for r in verdict.reasons)
    assert any("10 שניות" in r for r in verdict.reasons)


def test_label_alone_or_length_alone_stays_yellow():
    assert decide(_labeled(duration_hint=False)).color == YELLOW
    length_only = _base(CheckResult("source", None, 0.0, ["חפשו את התמונות"]))
    length_only["fingerprint"] = CheckResult("fingerprint", 0.6, 0.3, ["הסרטון באורך 10 שניות בדיוק."])
    assert decide(length_only).color == YELLOW
    hashtag_and_length = _base(CheckResult("source", 0.7, 0.6, ["בפוסט יש #ai"]))  # תגית, לא תווית
    hashtag_and_length["fingerprint"] = length_only["fingerprint"]
    assert decide(hashtag_and_length).color == YELLOW
