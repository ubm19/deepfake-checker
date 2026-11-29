"""בדיקות לשכבת המקור וההקשר: תאריך הפוסט וסימוני AI בפוסט. בלי אינטרנט."""
from datetime import date

from checker.check_source import check, find_ai_labels
from checker.fetch import summarize_info
from checker.judge import GREEN, RED, YELLOW, decide
from checker.types import CheckResult, Media

TODAY = date(2026, 11, 29)


def media(post=None):
    return Media(video_path="x.mp4", workdir="/tmp", post=post or {})


def test_no_post_gives_no_score_and_search_tip():
    res = check(media(), today=TODAY)
    assert res.fake_score is None
    assert "Google Lens" in res.reasons[-1]


def test_old_post_is_flagged_first():
    res = check(media({"upload_date": "20240807"}), today=TODAY)
    assert res.details["old_post"] is True
    assert "07.08.2024" in res.reasons[0] and "הקשר שקרי" in res.reasons[0]
    assert res.fake_score is None  # תאריך ישן לא אומר שהסרטון מזויף


def test_recent_post_is_not_flagged():
    res = check(media({"upload_date": "20261125"}), today=TODAY)
    assert "old_post" not in res.details
    assert any("25.11.2026" in r for r in res.reasons)


def test_ai_hashtags_found_in_title_description_and_tags():
    assert "#ai" in find_ai_labels({"title": "Bunnies on a trampoline #AI #funny"})
    assert "#sora" in find_ai_labels({"description": "made this with #sora"})
    assert "#aigenerated" in find_ai_labels({"tags": ["aigenerated", "cats"]})
    assert "נוצר בבינה מלאכותית" in find_ai_labels({"description": "הסרטון נוצר בבינה מלאכותית"})


def test_no_false_ai_labels():
    assert find_ai_labels({"title": "#aid for flood victims, she said", "tags": ["rain", "said"]}) == []
    assert find_ai_labels({}) == []


def test_ai_label_gives_score():
    res = check(media({"title": "crazy helicopter landing #ai #veo3"}), today=TODAY)
    assert res.fake_score >= 0.6
    assert "סימון של AI" in res.reasons[0]


def _results(source, image=None):
    out = {name: CheckResult(name, None, 0.0, ["אין מידע"])
           for name in ("signature", "image", "audio", "content")}
    out["source"] = source
    if image is not None:
        out["image"] = CheckResult("image", image, 0.7, ["ניתוח תמונה"])
    return out


def test_judge_real_but_old_video_is_yellow_with_date_first():
    source = check(media({"upload_date": "20240807"}), today=TODAY)
    verdict = decide(_results(source, image=0.05))
    assert verdict.color == YELLOW
    assert "07.08.2024" in verdict.reasons[0]


def test_judge_ai_label_with_clean_image_is_yellow_not_green_or_red():
    source = check(media({"title": "#ai"}), today=TODAY)
    verdict = decide(_results(source, image=0.05))
    assert verdict.color == YELLOW


def test_judge_recent_post_and_clean_image_stays_green():
    source = check(media({"upload_date": "20261128"}), today=TODAY)
    assert decide(_results(source, image=0.05)).color == GREEN


def test_judge_strong_image_with_ai_label_is_red():
    source = check(media({"title": "#ai"}), today=TODAY)
    verdict = decide(_results(source, image=0.95))
    assert verdict.color == RED
    assert any("סימון של AI" in r for r in verdict.reasons)


def test_summarize_info_keeps_only_needed_fields():
    info = {"title": "t", "upload_date": "20240807", "formats": [1, 2, 3],
            "description": "x" * 5000, "tags": list(range(50)), "http_headers": {"a": 1}}
    post = summarize_info(info)
    assert set(post) == {"title", "upload_date", "description", "tags"}
    assert len(post["description"]) == 2000 and len(post["tags"]) == 30
    assert summarize_info(None) == {}
