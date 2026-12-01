"""גלריית תמונות המפתח באפליקציה, בשביל חיפוש תמונות הפוך (Google Lens, TinEye).

הבעיה: בסוף כל בדיקה cleanup() מוחק את כל הקבצים הזמניים, כולל תמונות המפתח (פרטיות).
הפתרון: לפני המחיקה מעתיקים את תמונות המפתח לתיקייה קטנה משלהן (pipeline.analyze עושה את זה),
והאפליקציה מציגה אותן בגלריה. את התיקיות האלה מוחקים בתחילת הבדיקה הבאה.

כל הפונקציות כאן לא זורקות שגיאות: אם משהו נכשל, פשוט לא תהיה גלריה, והדוח עדיין יוצג.
"""
import os
import shutil
import tempfile
import time
import uuid

# תיקייה בתוך תיקיית הזמניים של המערכת. Gradio מרשה להציג קבצים משם.
GALLERY_ROOT = os.path.join(tempfile.gettempdir(), "deepfake_checker_gallery")

# בדיקה חדשה מוחקת רק תיקיות שלא נגעו בהן יותר מדקה. כך לא מוחקים תמונות של משתמש אחר
# שהבדיקה שלו הסתיימה בדיוק באותו רגע (ב-Hugging Face כמה אנשים יכולים להשתמש באפליקציה יחד).
KEEP_SECONDS = 60


def clear_old_runs(root: str = GALLERY_ROOT, keep_seconds: float = KEEP_SECONDS) -> None:
    """מוחק את תיקיות התמונות של בדיקות קודמות."""
    try:
        names = os.listdir(root)
    except OSError:  # התיקייה עוד לא קיימת: אין מה למחוק
        return
    now = time.time()
    for name in names:
        path = os.path.join(root, name)
        try:
            if now - os.path.getmtime(path) >= keep_seconds:
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass


def new_run_path(root: str = GALLERY_ROOT) -> str:
    """נתיב לתיקייה חדשה בשביל הבדיקה הזו. התיקייה עצמה נוצרת רק כשמעתיקים אליה תמונות."""
    return os.path.join(root, "run_" + uuid.uuid4().hex)


def copy_keyframes(paths, dest: str) -> list:
    """מעתיק את תמונות המפתח לתיקייה dest ומחזיר את הנתיבים החדשים.

    תמונה שלא קיימת (או שההעתקה שלה נכשלה) פשוט מדלגים עליה.
    """
    if not paths:
        return []
    try:
        os.makedirs(dest, exist_ok=True)
    except OSError:
        return []
    copied = []
    for i, src in enumerate(paths, 1):
        # מספר עם שתי ספרות (01, 02...) כדי שהסדר יישמר גם כשממיינים לפי שם
        target = os.path.join(dest, f"frame_{i:02d}.jpg")
        try:
            shutil.copyfile(src, target)
        except OSError:
            continue
        copied.append(target)
    return copied


def list_frames(folder: str) -> list:
    """התמונות שהועתקו לתיקייה, לפי הסדר בסרטון. תיקייה שלא קיימת = רשימה ריקה."""
    try:
        names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".jpg"))
    except OSError:
        return []
    return [os.path.join(folder, n) for n in names]


def gallery_items(paths) -> list:
    """זוגות (תמונה, כיתוב) בשביל gr.Gallery."""
    return [(path, f"תמונה {i}") for i, path in enumerate(paths, 1)]
