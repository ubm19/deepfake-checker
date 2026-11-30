"""tropa-voice-mini: גלאי קול AI (wav2vec2 XLS-R-300M), רישיון Apache-2.0, כ-1.3GB.

מודל: https://huggingface.co/wasitaigeneratedcom/ai-voice-detector-small
לפי היוצרים: נבדק על הרבה מחוללי קול מסחריים (ElevenLabs, MiniMax, Gemini TTS, OpenAI TTS ועוד).
המספרים שלהם לא נבדקו באופן עצמאי, ואין בדיקה על עברית או על הקול של Sora/Veo, ולכן מודדים אצלנו.
את קובץ הקוד שלהם (tropa_detector.py) העתקנו לכאן ובדקנו, במקום לייבא קוד מהאינטרנט בזמן ריצה.
"""
import threading

NAME = "Tropa"
REPO = "wasitaigeneratedcom/ai-voice-detector-small"
REVISION = "4858b4064b1f8530def904e6340d2780ad847160"
LICENSE = "Apache-2.0"
REQUIRES = ("torch", "transformers", "safetensors", "huggingface_hub", "numpy")
MAX_SECONDS = 45  # מספיק לשיפוט, ושומר על זמן סביר במעבד רגיל (בערך 15 שניות)

_detector = None
_lock = threading.Lock()


def _load():
    global _detector
    with _lock:
        if _detector is None:
            from huggingface_hub import snapshot_download

            from .tropa_detector import VoiceDetector

            path = snapshot_download(REPO, revision=REVISION,
                                     allow_patterns=["config.json", "serving_head.json", "model.safetensors"])
            _detector = VoiceDetector.from_pretrained(path, device="cpu")  # תיקייה מקומית: בלי הורדה נוספת
    return _detector


def score(audio) -> float:
    detector = _load()
    result = detector(audio[: MAX_SECONDS * 16000], batch_size=8)
    return float(result["ai_score"])
