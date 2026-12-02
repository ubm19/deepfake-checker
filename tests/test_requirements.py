"""האפליקציה לא מתקינה torch: Smaug יצא מהשופט (PR #38), והמוח שלנו צריך רק numpy.

אם מישהו מחזיר בטעות את החבילות הכבדות להתקנה של האפליקציה, הבדיקה הזו נכשלת.
ה-benchmark ממשיך להתקין אותן, כדי להשוות בין Smaug לבין המוח.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as fh:
        return fh.read()


def _packages(text):
    """שמות החבילות בקובץ requirements (בלי הערות ובלי אפשרויות כמו -r)."""
    names = []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith("-"):
            names.append(re.split(r"[<>=\[ ]", line)[0].lower())
    return names


def test_app_does_not_install_torch():
    app = _read("requirements.txt")
    assert "requirements-smaug.txt" not in app.split("#")[0] and "-r requirements-smaug.txt" not in app
    assert not {"torch", "torchvision", "transformers", "sentence-transformers"} & set(_packages(app))
    assert "numpy" in _packages(app)  # המנוע המתמטי והמוח


def test_benchmark_still_measures_smaug():
    workflow = _read(os.path.join(".github", "workflows", "benchmark.yml"))
    assert "-r requirements-smaug.txt" in workflow
    assert "torch" in _packages(_read("requirements-smaug.txt"))
