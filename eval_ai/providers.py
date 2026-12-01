"""מי עונה על השאלות: Claude דרך ה-API, או תשובות שהועתקו ידנית מאפליקציות צ'אט.

המפתח נלקח רק ממשתנה סביבה (ANTHROPIC_API_KEY), לעולם לא מהקוד (חוק 4 ב-AGENTS.md).
גם שם המודל נלקח ממשתנה סביבה (EVAL_CLAUDE_MODEL), כדי שיהיה ברור בדיוק איזה מודל נבדק.
"""
import base64
import csv
import os

import requests

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


class ClaudeProvider:
    """שולח תמונות ושאלה ל-Claude ומחזיר את הטקסט של התשובה."""

    def __init__(self, model: str = None, api_key: str = None, temperature: str = None):
        self.model = model or os.getenv("EVAL_CLAUDE_MODEL", "")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        # 0 = תמיד אותה תשובה לאותה שאלה (טוב למחקר). ריק = לא שולחים, והמודל בוחר בעצמו.
        self.temperature = os.getenv("EVAL_TEMPERATURE", "0") if temperature is None else temperature
        if not self.model or not self.api_key:
            raise RuntimeError("חסרים ANTHROPIC_API_KEY או EVAL_CLAUDE_MODEL (ראו .env.example).")
        self.name = f"claude:{self.model}"

    def payload(self, images: list, prompt: str) -> dict:
        """גוף הבקשה: קודם התמונות (JPEG ב-base64), ואז השאלה."""
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.b64encode(img).decode("ascii")}}
                   for img in images]
        content.append({"type": "text", "text": prompt})
        body = {"model": self.model, "max_tokens": 500, "messages": [{"role": "user", "content": content}]}
        if self.temperature != "":
            body["temperature"] = float(self.temperature)
        return body

    def ask(self, images: list, prompt: str, key: tuple = None) -> str:
        headers = {"x-api-key": self.api_key, "anthropic-version": API_VERSION,
                   "content-type": "application/json"}
        response = requests.post(API_URL, json=self.payload(images, prompt), headers=headers, timeout=120)
        response.raise_for_status()
        return "".join(block.get("text", "") for block in response.json().get("content", [])
                       if block.get("type") == "text")


class ManualProvider:
    """תשובות שהעתקתם ידנית מאפליקציית צ'אט (בחינם), מקובץ CSV עם העמודות:
    url, language, framing, answer   (answer = כל הטקסט שהמודל ענה).
    """

    def __init__(self, path: str, name: str = "manual"):
        self.name = name
        with open(path, encoding="utf-8-sig") as fh:
            self.answers = {(r["url"].strip(), r["language"].strip(), r["framing"].strip()): r["answer"]
                            for r in csv.DictReader(fh)}

    def ask(self, images: list, prompt: str, key: tuple = None) -> str:
        if key not in self.answers:
            raise KeyError(f"אין תשובה ידנית עבור {key}")
        return self.answers[key]
