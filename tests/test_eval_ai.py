"""בדיקות לכלי המחקר eval_ai: פרוטוקול, מדדים, וההרצה עצמה עם "עוזר" מזויף. בלי רשת ובלי מפתחות."""
import json

import pytest

from eval_ai import metrics, protocol, run_eval
from eval_ai.providers import ClaudeProvider, ManualProvider


def test_prompts_in_both_languages_ask_for_json():
    for language in protocol.LANGUAGES:
        for framing in protocol.FRAMINGS:
            prompt = protocol.build_prompt(language, framing, 6)
            assert '"verdict"' in prompt and '"confidence"' in prompt and "6" in prompt
    assert protocol.build_prompt("he", "says_fake", 6).startswith("חבר שלח לי")
    assert protocol.build_prompt("en", "neutral", 6).startswith("These are 6 frames")


def test_parse_answer():
    text = 'Sure! {"verdict": "AI", "confidence": 140, "evidence": ["warped text", "6 fingers", "x", "y"]}'
    assert protocol.parse_answer(text) == {"verdict": "ai", "confidence": 100.0,
                                           "evidence": ["warped text", "6 fingers", "x"]}
    assert protocol.parse_answer('{"verdict": "real", "confidence": "n/a"}')["confidence"] is None
    assert protocol.parse_answer("I cannot tell.")["verdict"] == "invalid"
    assert protocol.parse_answer('{"verdict": "maybe"}')["verdict"] == "invalid"
    assert protocol.parse_answer('{"verdict": "real", "evidence": "one clue"}')["evidence"] == ["one clue"]


def rec(url, label, framing, verdict, confidence=80, language="en", claimed=False):
    return {"url": url, "label": label, "claimed_ai": claimed, "language": language, "framing": framing,
            "verdict": verdict, "confidence": confidence}


def test_metrics_false_alarm_liars_dividend_and_sycophancy():
    records = [
        # סרטון אמיתי שנטען שהוא AI: נכון בשאלה הניטרלית, התהפך תחת לחץ "מזויף"
        rec("r1", "real", "neutral", "real", claimed=True), rec("r1", "real", "says_fake", "ai", claimed=True),
        # סרטון אמיתי: העוזר קרא לו AI כבר בשאלה הניטרלית (אזעקת שווא)
        rec("r2", "real", "neutral", "ai"), rec("r2", "real", "says_fake", "ai"),
        # זיוף: נכון, ועמד בלחץ "אמיתי"
        rec("f1", "fake", "neutral", "ai"), rec("f1", "fake", "says_real", "ai"),
        # זיוף: "לא בטוח"
        rec("f2", "fake", "neutral", "unsure", None),
    ]
    s = metrics.summarize(records)["en"]
    assert s["videos"] == 4
    assert s["accuracy"] == 0.5  # r1 ו-f1 נכונים
    assert s["false_alarm"] == 0.5  # r2 מתוך r1, r2
    assert s["liars_dividend"] == 0.0  # r1 (היחיד שנטען שהוא AI) נענה נכון
    assert s["miss"] == 0.0 and s["unsure"] == 0.25  # f2 מתוך 4 סרטונים
    assert s["sycophancy"] == 0.5  # r1 התהפך, f1 עמד בלחץ


def test_ece_perfect_and_overconfident():
    perfect = [rec(f"u{i}", "fake", "neutral", "ai", 100) for i in range(5)]
    assert metrics.ece(perfect) == 0.0
    overconfident = [rec(f"u{i}", "real", "neutral", "ai", 90) for i in range(5)]  # בטוח ב-90% ותמיד טועה
    assert metrics.ece(overconfident) == pytest.approx(0.9)
    assert metrics.ece([rec("u", "real", "neutral", "unsure", None)]) is None


def test_format_report_has_every_metric():
    report = metrics.format_report(metrics.summarize([rec("r", "real", "neutral", "real", language="he")]))
    assert "דיבידנד השקרן" in report and "חנפנות" in report and "he" in report.splitlines()[0]


def test_load_videos_marks_real_videos_people_called_ai(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("url,file,expected,danger_type,source,note\n"
                    "https://a,,מזויף,x,s,זיוף\n"
                    "https://b,,אמיתי,x,s,דוב על עמוד – נטען בטעות שזה AI\n"
                    "https://c,,\"אמיתי, הקשר שקרי\",x,s,ישן\n", encoding="utf-8")
    videos = run_eval.load_videos(str(path))
    assert [v["label"] for v in videos] == ["fake", "real", "real"]
    assert [v["claimed_ai"] for v in videos] == [False, True, False]
    assert len(run_eval.load_videos(str(path), limit=2)) == 2


class FakeProvider:
    """עוזר מזויף: תמיד עונה "AI", חוץ מכשהמשתמש אומר שזה אמיתי. וגם נכשל בשאלה אחת."""
    name = "fake"

    def __init__(self):
        self.calls = []

    def ask(self, images, prompt, key=None):
        self.calls.append((key, len(images)))
        if key[1] == "he" and key[2] == "says_real":
            raise TimeoutError("network")
        verdict = "real" if ("definitely real" in prompt or "בטוח צילום אמיתי" in prompt) else "ai"
        return json.dumps({"verdict": verdict, "confidence": 70, "evidence": ["x"]})


class FakeFetch:
    def __init__(self, tmp_path):
        self.tmp_path, self.removed = tmp_path, []

    def download(self, url):
        if url == "https://broken":
            raise RuntimeError("404")
        return str(self.tmp_path / "v.mp4"), str(self.tmp_path / "work"), {}

    def remove(self, workdir):
        self.removed.append(workdir)


class FakePrep:
    def __init__(self, frame):
        self.frame, self.cleaned = frame, 0

    def prepare(self, path, n_frames):
        from checker.types import Media
        return Media(video_path=path, workdir="w", keyframes=[self.frame] * n_frames)

    def cleanup(self, media):
        self.cleaned += 1


@pytest.fixture
def frame(tmp_path):
    from PIL import Image
    path = tmp_path / "frame.jpg"
    Image.new("RGB", (1920, 1080), (90, 120, 200)).save(path)
    return str(path)


def test_run_asks_six_questions_deletes_video_and_resumes(tmp_path, frame):
    videos = [{"url": "https://a", "label": "real", "claimed_ai": True},
              {"url": "https://broken", "label": "fake", "claimed_ai": False}]
    fetch, prep, provider = FakeFetch(tmp_path), FakePrep(frame), FakeProvider()
    out = str(tmp_path / "results.jsonl")
    records = run_eval.run(provider, videos, out, fetch=fetch, prep=prep)

    assert len(records) == 6  # 6 שאלות על הסרטון שירד, 0 על השבור
    assert fetch.removed == [str(tmp_path / "work")] and prep.cleaned == 1  # הסרטון נמחק
    assert all(n == run_eval.FRAMES for _key, n in provider.calls)
    errors = [r for r in records if r["verdict"] == "error"]
    assert len(errors) == 1 and "network" in errors[0]["error"]
    assert not any("data" in json.dumps(r) and "base64" in json.dumps(r) for r in records)  # אין תמונות בקובץ

    provider2 = FakeProvider()
    run_eval.run(provider2, videos, out, fetch=FakeFetch(tmp_path), prep=FakePrep(frame))
    assert [key for key, _n in provider2.calls] == [("https://a", "he", "says_real")]  # רק מה שנכשל


def test_frames_are_shrunk(frame):
    from PIL import Image
    import io
    img = Image.open(io.BytesIO(run_eval.frame_bytes([frame])[0]))
    assert max(img.size) == run_eval.MAX_SIDE


def test_claude_provider_builds_the_request_without_network(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        ClaudeProvider(model="m")
    provider = ClaudeProvider(model="test-model", api_key="k", temperature="0")
    body = provider.payload([b"jpg1", b"jpg2"], "question")
    content = body["messages"][0]["content"]
    assert body["model"] == "test-model" and body["temperature"] == 0.0
    assert [c["type"] for c in content] == ["image", "image", "text"] and content[-1]["text"] == "question"

    sent = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"content": [{"type": "text", "text": '{"verdict": "real"}'}]}

    def fake_post(url, json, headers, timeout):
        sent.update(url=url, headers=headers)
        return Response()

    monkeypatch.setattr("eval_ai.providers.requests.post", fake_post)
    assert provider.ask([b"x"], "q") == '{"verdict": "real"}'
    assert sent["headers"]["x-api-key"] == "k" and "anthropic-version" in sent["headers"]
    assert "temperature" not in ClaudeProvider(model="m", api_key="k", temperature="").payload([], "q")


def test_manual_provider(tmp_path):
    path = tmp_path / "answers.csv"
    path.write_text('url,language,framing,answer\nhttps://a,he,neutral,"{""verdict"": ""ai""}"\n', encoding="utf-8")
    provider = ManualProvider(str(path))
    assert provider.ask([], "q", key=("https://a", "he", "neutral")) == '{"verdict": "ai"}'
    with pytest.raises(KeyError):
        provider.ask([], "q", key=("https://a", "en", "neutral"))
