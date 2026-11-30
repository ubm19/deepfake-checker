"""Detectra: גלאי תמונות AI קטן (44MB) ומהיר, רץ במעבד רגיל בלי GPU.

מודל: https://huggingface.co/TensorFold/detectra-v1 (רישיון MIT). קוד: https://github.com/ashhart/Detectra
זה כוונון (fine-tune) של Community Forensics (CVPR 2025, רישיון MIT), שאומן על תמונות מ-4,800 מחוללים,
ועוד מחוללים חדשים (DALL·E 3, Midjourney, Flux, SD3.5 ועוד). הוא אומן על תמונות, לא על וידאו.

הקובץ הוא ONNX, ולכן מריצים אותו עם onnxruntime בלבד: בלי torch, ובלי להריץ קוד של מישהו אחר.
העיבוד המקדים והכיול (calibration) הועתקו מהקוד של Detectra (extension/src/lib/engine.js, models.json).
"""
import hashlib
import math
import threading

NAME = "Detectra"
REPO = "TensorFold/detectra-v1"
REVISION = "d8709d3c39aa69ab862748badce0d4a06e90bf4c"  # הגרסה שהתוסף של Detectra עצמו נועל
FILENAME = "model.onnx"
SHA256 = "1414b9aafaa01a644ed706224973f09b53a1388282104409862df9893b1b962b"  # לוודא שקיבלנו בדיוק את הקובץ
LICENSE = "MIT"
REQUIRES = ("onnxruntime", "huggingface_hub", "numpy", "PIL")

RESIZE, CROP = 440, 384  # הצלע הקצרה -> 440, ואז ריבוע של 384 מהמרכז
MEAN = (0.485, 0.456, 0.406)  # נרמול ImageNet
STD = (0.229, 0.224, 0.225)
CAL_A, CAL_B = 1.121656, 0.506874  # כיול Platt מ-models.json: P = sigmoid(A * logit + B)

_session = None
_lock = threading.Lock()


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load():
    """מוריד את המודל (פעם אחת) ופותח אותו. בפעמים הבאות מחזיר את מה שכבר פתוח."""
    global _session
    with _lock:
        if _session is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(REPO, FILENAME, revision=REVISION)
            if _sha256(path) != SHA256:
                raise RuntimeError("Detectra model file does not match the expected sha256")
            _session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return _session


def preprocess(image):
    """תמונת PIL -> מערך float32 בצורה (1, 3, 384, 384), כמו בקוד של Detectra."""
    import numpy as np
    from PIL import Image

    img = image.convert("RGB")
    w, h = img.size
    scale = RESIZE / min(w, h)
    img = img.resize((max(CROP, round(w * scale)), max(CROP, round(h * scale))), Image.BILINEAR)
    w, h = img.size
    left, top = (w - CROP) // 2, (h - CROP) // 2
    img = img.crop((left, top, left + CROP, top + CROP))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def probability(logit: float) -> float:
    """ממיר את הפלט הגולמי של המודל להסתברות מכוילת. אצל Detectra: 0.65 ומעלה = AI."""
    return 1.0 / (1.0 + math.exp(-(CAL_A * logit + CAL_B)))


def score(images) -> list:
    session = _load()
    scores = []
    for image in images:  # המודל מקבל תמונה אחת בכל פעם
        out = session.run(["logit"], {"pixel_values": preprocess(image)})[0]
        scores.append(probability(float(out.reshape(-1)[0])))
    return scores
