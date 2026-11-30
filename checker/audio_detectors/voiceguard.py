"""voice-deepfake-guard-base: גלאי קול AI (wav2vec2 XLS-R-300M), רישיון Apache-2.0.

מודל: https://huggingface.co/Tamarillo/voice-deepfake-guard-base
משתמשים בגרסת ה-ONNX המכווצת (INT8, כ-355MB): רצה עם onnxruntime בלבד, מהר, בלי torch.
המודל אומן על קטעים של 1-4 שניות, אז חותכים את הקול לחלונות של 4 שניות.
כמו ב-Tropa, הציון של הסרטון הוא ממוצע 30% מהחלונות החשודים ביותר.
"""
import math
import threading

NAME = "VoiceGuard"
REPO = "Tamarillo/voice-deepfake-guard-base"
REVISION = "677807c191101933f5b3cb575442b832a06b7fe7"
FILENAME = "onnx/model_quantized.onnx"
LICENSE = "Apache-2.0"
REQUIRES = ("onnxruntime", "huggingface_hub", "numpy")
SR = 16000
WINDOW = 4 * SR
MAX_SECONDS = 60
TEMPERATURE = 0.9838  # מ-calibration.json של המודל
TOP_FRACTION = 0.3

_session = None
_lock = threading.Lock()


def _load():
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(REPO, FILENAME, revision=REVISION)
            _session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return _session


def windows(audio) -> list:
    """חלונות של 4 שניות בלי חפיפה. חלון כמעט שקט (בלי קול) לא נבדק."""
    import numpy as np

    audio = np.asarray(audio, dtype=np.float32)[: MAX_SECONDS * SR]
    out = []
    for start in range(0, max(1, len(audio) - SR + 1), WINDOW):  # חלון אחרון קצר מ-1 שנייה מדלגים
        clip = audio[start:start + WINDOW]
        if len(clip) < SR or clip.std() < 1e-3:
            continue
        out.append(((clip - clip.mean()) / (clip.std() + 1e-6)).astype(np.float32))
    return out


def fake_probability(logits) -> float:
    """שני פלטים: [מזויף, אמיתי]. softmax עם הטמפרטורה של המודל, ומחזירים את ההסתברות של "מזויף"."""
    a, b = (float(x) / TEMPERATURE for x in logits[:2])
    m = max(a, b)
    ea, eb = math.exp(a - m), math.exp(b - m)
    return ea / (ea + eb)


def score(audio) -> float:
    clips = windows(audio)
    if not clips:
        raise ValueError("no speech-like audio windows")
    session = _load()
    name = session.get_inputs()[0].name
    probs = sorted((fake_probability(session.run(None, {name: c[None, :]})[0][0]) for c in clips), reverse=True)
    k = max(1, math.ceil(TOP_FRACTION * len(probs)))
    return sum(probs[:k]) / k
