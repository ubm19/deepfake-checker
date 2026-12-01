"""Smaug: גלאי תמונות AI של Abacus.AI, שלפי הכרטיס שלו אומן גם על תמונות מסרטוני Sora 2 ו-Veo 3.

מודל: https://huggingface.co/abacusai/Smaug-AI-Image-Detector (רישיון Apache-2.0).
הוא גדול (כ-900MB, כ-1.8GB זיכרון במעבד) ואיטי יותר מ-Detectra. החבילות שלו כבדות (torch,
transformers, sentence-transformers), ולכן הן בקובץ נפרד, requirements-smaug.txt (ש-requirements.txt כולל).

את קובץ הקוד הקטן שלהם (smaug_image_detect.py) העתקנו לכאן, בדקנו אותו ונעלנו גרסה,
במקום לייבא קוד שיורד מהאינטרנט בזמן ריצה. ראו smaug_image_detect.py בתיקייה הזו.
הערה: כל המספרים בכרטיס של המודל נמדדו על ידי החברה עצמה. לכן מודדים אותו אצלנו (run_tests.py).
"""
import os
import threading

NAME = "Smaug"
REPO = "abacusai/Smaug-AI-Image-Detector"
REVISION = "c7c95951e04a87b884a4ad479401b1128c3903bd"  # 2026-10-21
LICENSE = "Apache-2.0"
REQUIRES = ("torch", "sentence_transformers", "huggingface_hub", "PIL")

# כמה חיתוכים לבדוק מכל תמונה: 3 (ברירת המחדל שלהם, מדויק יותר) או 1 (פי 3 מהיר יותר)
CROPS = int(os.getenv("SMAUG_CROPS", "1"))

_detector = None
_lock = threading.Lock()


def _load():
    global _detector
    with _lock:
        if _detector is None:
            from huggingface_hub import snapshot_download

            from .smaug_image_detect import SmaugImageDetect

            import torch  # BENCH ONLY: half of the cores, so Smaug and Whisper do not fight over the CPU
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
            path = snapshot_download(REPO, revision=REVISION)  # כ-900MB, פעם אחת
            _detector = SmaugImageDetect.from_pretrained(path, device="cpu")
    return _detector


def score(images) -> list:
    detector = _load()
    result = detector(list(images), crops=CROPS, batch_size=8)
    return [float(p) for p in result]
