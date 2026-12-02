"""בדיקות לטביעת האצבע של הקובץ (checker/check_fingerprint.py), עם פלט ffprobe לדוגמה.

בלי סרטונים, בלי ffmpeg ובלי אינטרנט: המילונים כאן נראים כמו מה ש-ffprobe מחזיר.
"""
import run_tests
from checker import check_fingerprint as fp
from checker.judge import decide
from checker.types import CheckResult, Media


def probe(duration="13.467", fps="30/1", tags=None, audio=True, width=720, height=1280):
    """פלט ffprobe מינימלי, כמו ב-media.metadata."""
    streams = [{"codec_type": "video", "codec_name": "h264", "width": width, "height": height,
                "avg_frame_rate": fps, "r_frame_rate": fps, "duration": duration,
                "tags": {"handler_name": "VideoHandler"}}]
    if audio:
        streams.append({"codec_type": "audio", "sample_rate": "44100", "duration": duration})
    return {"streams": streams,
            "format": {"duration": duration, "tags": {"encoder": "Lavf60.16.100", **(tags or {})}}}


def media(metadata):
    return Media(video_path="x.mp4", workdir="/tmp", metadata=metadata)


def test_parse_fps():
    assert fp.parse_fps("24/1") == 24.0
    assert fp.parse_fps("24000/1001") == 23.976
    assert fp.parse_fps("30") == 30.0
    assert fp.parse_fps("0/0") is None
    assert fp.parse_fps("") is None
    assert fp.parse_fps(None) is None
    assert fp.parse_fps("abc") is None


def test_file_facts_reads_the_numbers():
    facts = fp.file_facts(probe(duration="8.041667", fps="24/1"))
    assert facts["duration"] == 8.042
    assert facts["fps"] == 24.0
    assert (facts["width"], facts["height"], facts["codec"]) == (720, 1280, "h264")
    assert facts["has_audio"] is True and facts["audio_rate"] == "44100"
    assert facts["tags"]["format.encoder"] == "Lavf60.16.100"
    assert facts["tags"]["video.handler_name"] == "VideoHandler"


def test_file_facts_never_raises_on_broken_metadata():
    assert fp.file_facts({})["duration"] is None
    assert fp.file_facts(None)["tags"] == {}
    facts = fp.file_facts({"streams": [{"codec_type": "video", "duration": "N/A",
                                        "avg_frame_rate": "0/0"}],
                           "format": {"duration": "5.0"}})
    assert facts["duration"] == 5.0  # אורך הערוץ לא תקין, אז לוקחים את האורך של הקובץ
    assert facts["fps"] is None


def test_phone_video_has_no_hints():
    """סרטון טלפון רגיל: אורך עקום, 30 פריימים. אין רמזים = אין מידע (None), לא 'אמיתי'."""
    res = fp.check(media(probe()))
    assert res.fake_score is None and res.error is None
    assert res.details["hints"] == []
    assert "לא אומר שהסרטון אמיתי" in res.reasons[0]


def test_exact_generator_length_is_a_weak_hint():
    res = fp.check(media(probe(duration="8.041667")))
    assert res.details["hints"] == ["length:8"]
    assert res.fake_score == fp.LENGTH_SCORE
    assert "8 שניות בדיוק" in res.reasons[0]


def test_length_far_from_round_number_is_not_a_hint():
    assert fp.find_hints({"duration": 8.3}) == []
    assert fp.find_hints({"duration": 7.0}) == []  # 7 שניות זה לא אורך של כלי AI נפוץ
    assert fp.find_hints({"duration": 45.0}) == []


def test_length_and_24_fps_together():
    res = fp.check(media(probe(duration="10.0", fps="24/1")))
    assert res.details["hints"] == ["length:10", "fps24:24.0"]
    assert res.fake_score == fp.TWO_HINTS_SCORE


def test_tv_rate_23_976_is_not_a_hint():
    """23.976 הוא הקצב של שידורי טלוויזיה, וגם סרטונים אמיתיים משתמשים בו. רק 24 בדיוק הוא רמז."""
    assert fp.find_hints({"fps": 23.976}) == []
    assert fp.find_hints({"fps": 24.0}) == [("fps24", 24.0)]
    res = fp.check(media(probe(duration="10.0", fps="24000/1001")))
    assert res.details["hints"] == ["length:10"] and res.fake_score == fp.LENGTH_SCORE


def test_60_fps_is_not_a_hint():
    assert fp.find_hints({"fps": 60.0}) == []
    assert fp.find_hints({"fps": 29.97}) == []


def test_ai_tool_name_in_tags_is_a_strong_hint():
    res = fp.check(media(probe(tags={"comment": "Created with Sora"})))
    assert ("tool", "Sora") in fp.find_hints(fp.file_facts(probe(tags={"comment": "Created with Sora"})))
    assert res.fake_score == fp.TOOL_TAG_SCORE
    assert "Sora" in res.reasons[0]


def test_no_false_tool_names():
    """מילים רגילות שדומות לשמות של כלים לא נחשבות."""
    for text in ("LumaFusion", "te veo mañana", "Lavf60.16.100", "vid:v0d044gc0000sorabc",
                 "ISO Media file produced by Google Inc."):
        assert fp.find_hints({"tags": {"format.comment": text}}) == [], text
    assert fp.find_hints({"tags": {"format.comment": "Google Veo 3"}}) == [("tool", "Veo")]


def test_no_metadata_is_an_error_not_a_crash():
    res = fp.check(media({}))
    assert res.fake_score is None and res.error == "no metadata"


def test_check_never_raises(monkeypatch):
    def broken(metadata):
        raise RuntimeError("boom")

    monkeypatch.setattr(fp, "file_facts", broken)
    res = fp.check(media(probe()))
    assert res.fake_score is None and "boom" in res.error


def _base(**scores):
    """תוצאות של הבדיקות הקבועות, בלי מידע, חוץ ממה שנותנים כאן."""
    out = {name: CheckResult(name, None, 0.0, ["אין מידע"])
           for name in ("signature", "source", "image", "audio", "content")}
    for name, score in scores.items():
        out[name] = CheckResult(name, score, 0.7, ["סיבה"])
    return out


def test_fingerprint_is_a_regular_check_now():
    from checker import pipeline

    assert "fingerprint" in pipeline.CHECKS and "fingerprint" not in pipeline.EXPERIMENTAL


def test_length_hint_blocks_green_with_its_reason():
    clean = _base(image=0.05, content=0.1)
    assert decide(clean).color == "ירוק"  # בלי הרמז: ירוק
    hint = fp.check(media(probe(duration="8.0")))
    verdict = decide({**clean, "fingerprint": hint})
    assert verdict.color == "צהוב" and "כלי AI" in verdict.headline
    assert "8 שניות בדיוק" in verdict.reasons[0]  # ההסבר לצהוב מופיע ראשון
    assert len(verdict.reasons) <= 3


def test_fingerprint_is_never_red():
    """גם הרמז הכי חזק (שם של כלי AI בקובץ), ואפילו יחד עם המוח שחושד, נשאר צהוב."""
    strong = CheckResult("fingerprint", fp.TOOL_TAG_SCORE, 0.6, ["שם של כלי AI בקובץ"])
    assert decide({**_base(), "fingerprint": strong}).color == "צהוב"
    with_brain = {**_base(image=0.3), "fingerprint": strong,
                  "brain": CheckResult("brain", 0.99, 0.3, ["הניתוח המתמטי שלנו"])}
    assert decide(with_brain).color == "צהוב"


def test_no_hint_changes_nothing():
    clean = _base(image=0.05, content=0.1)
    no_hint = fp.check(media(probe()))  # סרטון "טלפון": אין רמז, None
    assert decide({**clean, "fingerprint": no_hint}).color == "ירוק"
    assert decide({**_base(image=0.92), "fingerprint": no_hint}).color == "אדום"


def test_run_tests_columns_show_the_raw_numbers():
    res = fp.check(media(probe(duration="8.0", fps="24/1")))
    cols = run_tests.score_columns({"fingerprint": res})
    assert cols["score_fingerprint"] == 75
    assert cols["fingerprint_info"] == "8.0s 24fps 720x1280 h264 audio"
    assert cols["fingerprint_hints"] == "length:8 fps24:24.0"
    assert "format.encoder=Lavf60.16.100" in cols["fingerprint_tags"]
    assert "טביעת אצבע 75% (8.0s 24fps 720x1280 h264 audio)" in run_tests.scores_line(cols)


def test_run_tests_counts_no_hints_as_not_caught():
    """בהשוואת הגלאים: בדיקה שרצה ולא מצאה רמז נספרת "לא נתפס" (כמו סימן המים)."""
    rows = [
        {"expected": "מזויף", "score_fingerprint": 60, "fingerprint_ran": "1"},
        {"expected": "מזויף", "score_fingerprint": "", "fingerprint_ran": "1"},
        {"expected": "אמיתי", "score_fingerprint": "", "fingerprint_ran": "1"},
    ]
    lines = run_tests.compare_detectors(rows, thresholds=(50,))
    assert lines[0].startswith("טביעת אצבע: 2 זיופים, 1 אמיתיים")
    assert "תפס 1 מתוך 2 זיופים | סימן בטעות 0 מתוך 1 אמיתיים" in lines[1]


def test_generator_grid_aspect():
    from checker import check_fingerprint as cf

    assert cf.is_generator_grid(704, 1280) and cf.is_generator_grid(1280, 704)  # Sora/Veo על רשת של 64
    assert cf.is_generator_grid(320, 582) and cf.is_generator_grid(1080, 1964)  # אותו יחס אחרי הקטנה/הגדלה
    assert not cf.is_generator_grid(720, 1280) and not cf.is_generator_grid(1080, 1920)  # 16:9 של טלפון
    assert not cf.is_generator_grid(320, 568)  # הגרסה הקטנה של X ל-16:9
    assert not cf.is_generator_grid(None, 1280) and not cf.is_generator_grid(0, 0)
    assert cf.aspect_ratio(1280, 704) == cf.aspect_ratio(704, 1280)


def test_grid_aspect_is_measured_but_not_a_hint():
    """המועמד החדש נשמר ב-details, אבל לא משנה את הציון (חוק 3: קודם מודדים)."""
    from checker import check_fingerprint as cf

    meta = {"format": {"duration": "13.47"},
            "streams": [{"codec_type": "video", "width": 704, "height": 1280, "avg_frame_rate": "30/1",
                         "duration": "13.47"}, {"codec_type": "audio"}]}
    res = cf.check(Media(video_path="x.mp4", workdir="/tmp", metadata=meta))
    assert res.fake_score is None  # אין רמז "אמיתי" (אורך עקום, 30fps)
    assert res.details["grid_aspect"] == 1.0 and res.details["aspect"] == 1.8182
    assert res.details["hints"] == []
