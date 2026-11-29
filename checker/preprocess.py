"""עיבוד מקדים: חיתוך תמונות מפתח והפרדת הקול בעזרת ffmpeg."""
import json
import os
import shutil
import subprocess
import tempfile

from .types import Media

MAX_SECONDS = 90  # הגרסה הראשונה מיועדת לסרטונים קצרים
DEFAULT_FRAMES = 6


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def prepare(video_path: str, n_frames: int = DEFAULT_FRAMES) -> Media:
    """מחזיר Media עם תמונות מפתח וקובץ קול בתיקייה זמנית."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg לא מותקן. ב-Colab הוא מותקן מראש; במחשב צריך להתקין אותו.")
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    workdir = tempfile.mkdtemp(prefix="dfc_")

    probe = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", video_path,
    ])
    try:
        metadata = json.loads(probe.stdout or "{}")
    except json.JSONDecodeError:
        metadata = {}

    duration = None
    try:
        duration = float(metadata.get("format", {}).get("duration") or 0) or None
    except (TypeError, ValueError):
        pass

    # תמונות מפתח במרווחים שווים לאורך הסרטון (או 90 השניות הראשונות)
    keyframes = []
    span = min(duration or 0, MAX_SECONDS)
    if span > 0:
        for i in range(n_frames):
            t = span * (i + 0.5) / n_frames
            out = os.path.join(workdir, f"frame_{i}.jpg")
            _run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", video_path,
                  "-frames:v", "1", "-q:v", "2", "-y", out])
            if os.path.exists(out) and os.path.getsize(out) > 0:
                keyframes.append(out)

    # הקול: מונו, 16kHz, עד 90 שניות (הפורמט שרוב מודלי הקול מצפים לו)
    audio_path = os.path.join(workdir, "audio.wav")
    _run(["ffmpeg", "-v", "error", "-i", video_path, "-t", str(MAX_SECONDS),
          "-vn", "-ac", "1", "-ar", "16000", "-y", audio_path])
    if not (os.path.exists(audio_path) and os.path.getsize(audio_path) > 1000):
        audio_path = None

    return Media(video_path=video_path, workdir=workdir, keyframes=keyframes,
                 audio_path=audio_path, duration=duration, metadata=metadata)


def cleanup(media: Media) -> None:
    """מוחק את כל הקבצים הזמניים. נקרא תמיד בסוף בדיקה (פרטיות)."""
    shutil.rmtree(media.workdir, ignore_errors=True)
