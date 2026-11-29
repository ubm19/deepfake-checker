---
title: Deepfake Checker
emoji: 🔍
colorFrom: red
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# האם הסרטון מזויף? 🔍

מדביקים קישור לסרטון (טיקטוק, X, יוטיוב ועוד) או מעלים קובץ, ומקבלים רמזור בעברית:
🔴 כנראה מזויף · 🟡 חשוד, כדאי לבדוק · 🟢 לא מצאנו סימנים לזיוף.
יחד עם הרמזור מקבלים עד שלוש סיבות ומה לעשות עכשיו.

## איך זה עובד: חמש שכבות בדיקה

| # | שכבה | קובץ | מצב |
|---|------|------|-----|
| 1 | חתימה דיגיטלית (C2PA) | `checker/check_signature.py` | פעיל |
| 2 | מקור והקשר (תמונות מפתח לחיפוש הפוך) | `checker/check_source.py` | חצי ידני |
| 3 | גלאי AI לתמונה (Sightengine) | `checker/check_image.py` | פעיל עם מפתח |
| 4 | קול משובט | `checker/check_audio.py` | עוד לא (משימה 1) |
| 5 | תוכן: תמלול וחיפוש דפוסי הונאה | `checker/check_content.py` | פעיל |

`checker/judge.py` מחליט על הצבע, ו-`checker/report.py` כותב את הדוח.
כל בדיקה מחזירה `CheckResult` (ראו `checker/types.py`) ולא מפילה את השאר אם היא נכשלת.

## הרצה מהירה

```bash
pip install -r requirements.txt   # צריך גם ffmpeg במחשב
cp .env.example .env               # ומלאו את המפתחות של Sightengine
python app.py
```

בלי מפתחות האפליקציה עדיין רצה, אבל בלי גלאי ה-AI התשובה תהיה בדרך כלל צהוב.

## פרסום ב-Hugging Face

כל שינוי שנכנס ל-main עולה אוטומטית ל-Space (ראו `.github/workflows/deploy-hf.yml`).
צריך להגדיר פעם אחת: סוד `HF_TOKEN` ומשתנה `HF_SPACE` בהגדרות של הריפו בגיטהאב,
ואת המפתחות של Sightengine בהגדרות של ה-Space ב-Hugging Face.

## בדיקות

* `pytest -q tests` בודק את השופט ואת דפוסי ההונאה (בלי סרטונים, בלי אינטרנט). רץ אוטומטית ב-GitHub על כל שינוי.
* `python run_tests.py` מריץ את האפליקציה על כל הקישורים ב-`tests/labels.csv` (מוריד, בודק ומוחק כל סרטון לבד), ומדפיס כמה אזעקות שווא היו וכמה זיופים נתפסו. כדי להוסיף סרטון מוסיפים שורה עם קישור ועם התשובה הנכונה.

## עבודה עם סוכנים

סוכני קוד (משימה מתוזמנת של Claude, Codex וכו') קוראים את `AGENTS.md` לפני שהם עובדים.
משימות מוכנות להדבקה נמצאות ב-`TASKS.md`.

## פרטיות

הסרטון נמחק מהשרת בסוף כל בדיקה. סרטונים ומפתחות לעולם לא עולים לגיט (ראו `.gitignore`).
