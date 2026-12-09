"""בדיקות לחתימה הדיגיטלית (checker/check_signature.py, שכבה 1: C2PA).

בלי הספרייה האמיתית: שמים ב-sys.modules מודול c2pa מזויף, כך שהבדיקות עובדות
גם כשהספרייה מותקנת וגם כשלא. בלי סרטונים ובלי אינטרנט.
"""
import builtins
import json
import sys
import types

import pytest

from checker import check_signature
from checker.judge import NO_EVIDENCE_ACTION, RED, YELLOW, decide
from checker.types import CheckResult, Media

AI_REASON = "בקובץ יש חתימה דיגיטלית שמציינת שהוא נוצר או נערך ב-AI."
NO_SIGNATURE = "אין בקובץ חתימה דיגיטלית. זה נפוץ, ולא אומר שהסרטון מזויף."
IPTC = "http://cv.iptc.org/newscodes/digitalsourcetype/"


def media():
    return Media(video_path="x.mp4", workdir="/tmp")


def manifest(source_type):
    """מניפסט C2PA קטן, בצורה ש-Reader.json() מחזיר, עם digitalSourceType נתון."""
    action = {"action": "c2pa.created", "digitalSourceType": IPTC + source_type}
    return json.dumps({"active_manifest": "urn:1", "manifests": {"urn:1": {"assertions": [
        {"label": "c2pa.actions", "data": {"actions": [action]}}]}}})


def install_reader(monkeypatch, text="", open_error=None, json_error=None):
    """ספריית c2pa מזויפת עם ה-API החדש: c2pa.Reader(path).json().

    מחזיר רשימה שמתעדת מה קרה: איזה קובץ נפתח, והאם נקרא close."""
    log = []

    class Reader:
        def __init__(self, path):
            log.append(("open", path))
            if open_error is not None:
                raise open_error  # כך הספרייה מתנהגת כשאין חתימה

        def json(self):
            if json_error is not None:
                raise json_error
            return text

        def close(self):
            log.append("close")

    monkeypatch.setitem(sys.modules, "c2pa", types.SimpleNamespace(Reader=Reader))
    return log


# --- הספרייה חסרה או לא נטענת: "אין מידע", אף פעם לא שגיאה החוצה ---

def test_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "c2pa", None)  # כך import c2pa זורק ImportError
    res = check_signature.check(media())
    assert res.fake_score is None and res.error == "c2pa-python not installed"
    assert "לא זמינה" in res.reasons[0]


def test_library_that_fails_to_load(monkeypatch):
    """הספרייה מותקנת, אבל הקובץ המהודר שלה לא נטען (למשל במחשב אחר). היא זורקת RuntimeError."""
    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "c2pa":
            raise RuntimeError("Could not find libc2pa_c.so in any of the search paths")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    res = check_signature.check(media())  # לפני התיקון: RuntimeError יצא החוצה
    assert res.fake_score is None and "libc2pa_c.so" in res.error
    assert "לא זמינה" in res.reasons[0]


# --- יש חתימה ---

def test_ai_signature(monkeypatch):
    log = install_reader(monkeypatch, manifest("trainedAlgorithmicMedia"))
    res = check_signature.check(media())
    assert res.fake_score == 0.95 and res.reasons == [AI_REASON] and res.error is None
    assert log == [("open", "x.mp4"), "close"]


@pytest.mark.parametrize("marker", check_signature.AI_MARKERS)
def test_every_ai_marker_any_case(monkeypatch, marker):
    for text in (marker, marker.upper(), "x " + marker.capitalize() + " y"):
        install_reader(monkeypatch, text)
        assert check_signature.check(media()).fake_score == 0.95, text


def test_signature_without_ai(monkeypatch):
    install_reader(monkeypatch, manifest("digitalCapture"))
    res = check_signature.check(media())
    assert res.fake_score == 0.2 and "לא מצוין בה שימוש ב-AI" in res.reasons[0]


# --- אין חתימה: המצב הרגיל. "אין מידע", לא "אמיתי" ולא "מזויף" ---

@pytest.mark.parametrize("error", [RuntimeError("no manifest"), ValueError("bad box"),
                                   OSError("No such file")])
def test_reader_error_means_no_signature(monkeypatch, error):
    install_reader(monkeypatch, open_error=error)
    res = check_signature.check(media())
    assert res.fake_score is None and res.reasons == [NO_SIGNATURE]
    assert str(error) in res.details["reader"]


@pytest.mark.parametrize("text", ["", "   \n ", None])
def test_empty_manifest_means_no_signature(monkeypatch, text):
    install_reader(monkeypatch, text)
    res = check_signature.check(media())
    assert res.fake_score is None and res.reasons == [NO_SIGNATURE]


def test_reader_is_closed_even_when_json_fails(monkeypatch):
    log = install_reader(monkeypatch, json_error=ValueError("broken json"))
    assert check_signature.check(media()).fake_score is None
    assert log[-1] == "close"


def test_old_api_read_file(monkeypatch):
    """גרסאות ישנות של הספרייה: אין Reader, יש read_file(path, data_dir)."""
    calls = []

    def read_file(path, data_dir):
        calls.append((path, data_dir))
        return manifest("compositeWithTrainedAlgorithmicMedia")

    monkeypatch.setitem(sys.modules, "c2pa", types.SimpleNamespace(read_file=read_file))
    assert check_signature.check(media()).fake_score == 0.95
    assert calls == [("x.mp4", None)]


# --- דרך השופט ---

def judge_with(signature):
    results = {name: CheckResult(name, None) for name in ("source", "image", "audio", "content")}
    results["signature"] = signature
    return decide(results)


def test_judge_ai_signature_alone_is_red(monkeypatch):
    install_reader(monkeypatch, manifest("trainedAlgorithmicMedia"))
    verdict = judge_with(check_signature.check(media()))
    assert verdict.color == RED and "חתימה" in verdict.headline
    assert verdict.reasons[0] == AI_REASON


def test_judge_signature_without_ai_is_not_green_or_red(monkeypatch):
    """חתימה בלי AI היא לא הוכחה שהסרטון אמיתי: בלי עוד ראיות זה צהוב של "אין ראיות"."""
    install_reader(monkeypatch, manifest("digitalCapture"))
    verdict = judge_with(check_signature.check(media()))
    assert verdict.color == YELLOW and verdict.actions[-1] == NO_EVIDENCE_ACTION
