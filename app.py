"""האפליקציה: מדביקים קישור לסרטון (או מעלים קובץ) ומקבלים רמזור בעברית.

להרצה במחשב או ב-Colab:  python app.py
ב-Hugging Face Spaces הקובץ הזה רץ אוטומטית.
"""
import os

import gradio as gr

from checker.fetch import FetchError
from checker.pipeline import analyze, analyze_url
from checker.report import to_markdown

try:
    from dotenv import load_dotenv  # מאפשר לשים מפתחות בקובץ .env מקומי

    load_dotenv()
except ImportError:
    pass

PRIVACY = ("🔒 הסרטון נבדק ונמחק מיד בסוף הבדיקה. לא שומרים אותו. "
           "זו הערכה אוטומטית, לא פסק דין.")
HOW_TO = ("בטיקטוק, באינסטגרם, ב-X או ביוטיוב: לוחצים **שיתוף** ואז **העתקת קישור**, "
          "ומדביקים כאן.")


def run(url, video_path=None):
    url = (url or "").strip()
    try:
        if url:
            verdict, results = analyze_url(url)
        elif video_path:
            verdict, results = analyze(video_path)
        else:
            return "הדביקו קישור לסרטון ולחצו **בדוק**."
    except FetchError as exc:
        return f"⚠️ {exc}"
    except Exception as exc:
        return f"משהו השתבש בבדיקה: {exc}"
    return to_markdown(verdict, results)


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


with gr.Blocks(title="האם הסרטון מזויף?") as demo:
    _markdown("# האם הסרטון מזויף?\nמדביקים קישור לסרטון שקיבלתם, ונבדוק אותו בחמש שכבות.")
    url = _textbox(label="קישור לסרטון", placeholder="https://www.tiktok.com/...", lines=1)
    _markdown(HOW_TO)
    with gr.Accordion("או: העלאת קובץ סרטון", open=False):
        video = gr.Video(label="קובץ סרטון", sources=["upload"])
    button = gr.Button("בדוק", variant="primary")
    output = _markdown()
    _markdown(PRIVACY)
    button.click(run, inputs=[url, video], outputs=output)
    url.submit(run, inputs=[url, video], outputs=output)


if __name__ == "__main__":
    demo.launch(share=bool(os.getenv("GRADIO_SHARE")))
