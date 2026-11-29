"""האפליקציה: מעלים סרטון ומקבלים רמזור בעברית.

להרצה במחשב או ב-Colab:  python app.py
ב-Hugging Face Spaces הקובץ הזה רץ אוטומטית.
"""
import os

import gradio as gr

from checker.pipeline import analyze
from checker.report import to_markdown

try:
    from dotenv import load_dotenv  # מאפשר לשים מפתחות בקובץ .env מקומי

    load_dotenv()
except ImportError:
    pass

PRIVACY = ("🔒 הסרטון נבדק ונמחק מיד בסוף הבדיקה. לא שומרים אותו. "
           "זו הערכה אוטומטית, לא פסק דין.")


def run(video_path):
    if not video_path:
        return "העלו סרטון קצר (עד דקה וחצי) ולחצו **בדוק**."
    try:
        verdict, results = analyze(video_path)
    except Exception as exc:
        return f"משהו השתבש בבדיקה: {exc}"
    return to_markdown(verdict, results)


def _markdown(value=""):
    try:
        return gr.Markdown(value, rtl=True)
    except TypeError:  # גרסאות ישנות של Gradio בלי rtl
        return gr.Markdown(value)


with gr.Blocks(title="האם הסרטון מזויף?") as demo:
    _markdown("# האם הסרטון מזויף?\nהעלו סרטון שקיבלתם ונבדוק אותו בחמש שכבות.")
    video = gr.Video(label="הסרטון", sources=["upload"])
    button = gr.Button("בדוק", variant="primary")
    output = _markdown()
    _markdown(PRIVACY)
    button.click(run, inputs=video, outputs=output)


if __name__ == "__main__":
    demo.launch(share=bool(os.getenv("GRADIO_SHARE")))
