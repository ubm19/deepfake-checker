"""גלאי קול מקומיים: מודלים פתוחים שמזהים דיבור שנוצר ב-AI (קול משובט, או הקול ש-Sora ו-Veo מייצרים).

כמו checker/detectors, רק לקול. כל גלאי הוא מודול עם:
    NAME, REPO, REVISION, LICENSE, REQUIRES
    score(audio) -> float   מקבל מערך numpy של קול (16kHz, מונו) ומחזיר הסתברות 0..1 שהדיבור נוצר ב-AI.
"""
import importlib
import importlib.util

DETECTORS = {
    "tropa": "checker.audio_detectors.tropa",
    "voiceguard": "checker.audio_detectors.voiceguard",
}


def load(name: str):
    return importlib.import_module(DETECTORS[name])


def missing_packages(name: str) -> list:
    return [pkg for pkg in load(name).REQUIRES if importlib.util.find_spec(pkg) is None]
