"""האפליקציה: מדביקים קישור לסרטון (או מעלים קובץ) ומקבלים רמזור בעברית.

להרצה במחשב או ב-Colab:  python app.py
ב-Hugging Face Spaces הקובץ הזה רץ אוטומטית.
"""
import logging
import os

import gradio as gr

from checker import gallery
from checker.check_source import LENS_URL, TINEYE_URL
from checker.fetch import FetchError
from checker.pipeline import analyze, analyze_url
from checker.preprocess import NotAVideoError
from checker.report import error_markdown, input_problem, to_markdown

logger = logging.getLogger("deepfake-checker")

try:
    from dotenv import load_dotenv  # מאפשר לשים מפתחות בקובץ .env מקומי

    load_dotenv()
except ImportError:
    pass

PRIVACY = ("🔒 הסרטון נבדק ונמחק מיד בסוף הבדיקה. לא שומרים אותו. "
           "זו הערכה אוטומטית, לא פסק דין.")
HOW_TO = ("בטיקטוק, באינסטגרם, ב-X או ביוטיוב: לוחצים **שיתוף** ואז **העתקת קישור**, "
          "ומדביקים כאן.")
FRAMES_HELP = ("### 🔎 חיפוש תמונות הפוך\n"
               "אלה תמונות מתוך הסרטון. אם אותה תמונה הופיעה ברשת כבר לפני הרבה זמן, "
               "ייתכן שהסרטון ישן או שהוציאו אותו מההקשר שלו.\n\n"
               "1. לוחצים על תמונה כדי להגדיל אותה, ואז על כפתור ההורדה ⬇️ כדי לשמור אותה.\n"
               "2. לוחצים על **Google Lens** או על **TinEye** (ייפתח בלשונית חדשה) ומעלים שם את התמונה.\n"
               "3. בודקים מתי ואיפה התמונה הופיעה לראשונה.\n\n"
               "<sub>התמונות נשמרות זמנית רק כדי להציג אותן כאן, ונמחקות בבדיקה הבאה.</sub>")


def _report(url, video_path, frames_dir):
    """מריץ את הבדיקה ומחזיר את הדוח בעברית (Markdown)."""
    problem = input_problem(url, video_path)  # אין מה לבדוק, או שיש גם קישור וגם קובץ
    if problem:
        return problem
    url = (url or "").strip()
    try:
        if url:
            verdict, results = analyze_url(url, frames_dir=frames_dir)
        else:
            verdict, results = analyze(video_path, frames_dir=frames_dir)
    except (FetchError, NotAVideoError) as exc:  # ההורדה נכשלה, או שזה לא סרטון: ההודעה כבר בעברית
        return error_markdown(exc)
    except Exception as exc:
        # תקלה לא צפויה. הפרטים הטכניים (השגיאה ושורת הקוד שנכשלה) נכתבים ללוג של השרת:
        # בקולאב מתחת לתא, וב-Hugging Face בלשונית Logs. המשתמש מקבל הודעה פשוטה בעברית.
        logger.exception("check failed")
        return error_markdown(exc)
    return to_markdown(verdict, results)


def run(url, video_path=None):
    """מחזיר לממשק שלושה דברים: הדוח, התמונות לגלריה, והאם להציג את אזור החיפוש ההפוך."""
    gallery.clear_old_runs()  # התמונות של בדיקות קודמות נמחקות כאן (פרטיות)
    frames_dir = gallery.new_run_path()
    report = _report(url, video_path, frames_dir)
    items = gallery.gallery_items(gallery.list_frames(frames_dir))
    return report, items, gr.update(visible=bool(items))


def _markdown(value=""):
    try:
        return gr.Markdown(value, rtl=True)
    except TypeError:  # גרסאות ישנות של Gradio בלי rtl
        return gr.Markdown(value)


def _textbox(**kwargs):
    try:
        return gr.Textbox(rtl=True, **kwargs)
    except TypeError:
        return gr.Textbox(**kwargs)


def _link_button(text, url):
    """כפתור שפותח אתר בלשונית חדשה, כדי שהדוח לא ייעלם."""
    try:
        return gr.Button(text, link=url, link_target="_blank")
    except TypeError:  # גרסאות ישנות של Gradio בלי link_target: קישור רגיל במקום כפתור
        return _markdown(f"[{text}]({url})")


def _blocks(**kwargs):
    """gr.Blocks שמוחק כל שעה את הקבצים ש-Gradio שמר אצלו (סרטונים שהועלו, תמונות הגלריה)
    אם עברה עליהם יותר משעה. כך תמונות מהסרטון לא נשארות על השרת (פרטיות)."""
    try:
        return gr.Blocks(delete_cache=(3600, 3600), **kwargs)
    except TypeError:  # גרסאות ישנות של Gradio בלי delete_cache
        return gr.Blocks(**kwargs)


with _blocks(title="האם הסרטון מזויף?") as demo:
    _markdown("# האם הסרטון מזויף?\nמדביקים קישור לסרטון שקיבלתם, ונבדוק אותו בחמש שכבות.")
    url = _textbox(label="קישור לסרטון", placeholder="https://www.tiktok.com/...", lines=1)
    _markdown(HOW_TO)
    with gr.Accordion("או: העלאת קובץ סרטון", open=False):
        video = gr.Video(label="קובץ סרטון", sources=["upload"])
    button = gr.Button("בדוק", variant="primary")
    output = _markdown()
    # תמונות המפתח לחיפוש הפוך. מוסתר עד שיש תמונות להציג.
    with gr.Column(visible=False) as frames_box:
        _markdown(FRAMES_HELP)
        with gr.Row():
            _link_button("🔎 Google Lens", LENS_URL)
            _link_button("🔎 TinEye", TINEYE_URL)
        frames = gr.Gallery(label="תמונות מפתח מהסרטון", columns=3, height="auto")
    _markdown(PRIVACY)
    outputs = [output, frames, frames_box]
    button.click(run, inputs=[url, video], outputs=outputs)
    url.submit(run, inputs=[url, video], outputs=outputs)
    # קישור או קובץ, לא שניהם: כשמעלים קובץ, הקישור הקודם נמחק מהתיבה, וכשמקלידים או מדביקים
    # קישור, הקובץ הקודם יורד. כך "בדוק" תמיד בודק את מה שהמשתמש נתן אחרון (ראו input_problem).
    # upload ו-input קורים רק כשהמשתמש עצמו משנה משהו, אז שתי המחיקות לא מפעילות זו את זו.
    video.upload(lambda: "", outputs=url, queue=False)
    url.input(lambda: None, outputs=video, queue=False)


if __name__ == "__main__":
    demo.launch(share=bool(os.getenv("GRADIO_SHARE")))
