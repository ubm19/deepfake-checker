# משימות מוכנות לסוכנים

איך משתמשים: סוכן הקוד (משימה מתוזמנת של Claude, או Codex במחשב) לוקח משימה אחת מכאן,
כותב את הקוד על ענף נפרד ופותח Pull Request. בודקים בגיטהאב שיש וי ירוק, קוראים את התיאור, ורק אז ממזגים.
משימה שהסתיימה מסמנים ב-✅ בכותרת שלה, כדי שהסוכן לא ייקח אותה שוב.
משימה אחת בכל פעם לכל קובץ, כדי ששני סוכנים לא ישנו את אותו קוד במקביל.
משימה שמסומנת ב-⏸️ היא ידנית: הסוכן לא לוקח אותה.

**סדר עדיפות לסוכן הלילה:** 3, 5, 2, 6, 1

---

## משימה 0: הקשר מהקישור (תאריך הפוסט וסימוני AI) ✅

נעשה ב-PR "Read the post behind a link": כשמדביקים קישור, האפליקציה קוראת את תאריך הפרסום
ואת הכותרת, התיאור והתגיות של הפוסט. פוסט ישן מקבל אזהרת הקשר, וסימון #ai בפוסט מדליק צהוב.

---

## משימה 1: בדיקת קול משובט (שכבה 4)

```
Read AGENTS.md first. Implement checker/check_audio.py so it detects synthetic or cloned speech.
Use a free, open-source audio anti-spoofing / audio-deepfake-detection model from Hugging Face
that runs on CPU (for example a wav2vec2- or AASIST-based classifier). Pick one with a clear
license and document its model id and license in a comment.
Input: media.audio_path (16 kHz mono wav, up to 90 s). Score a few windows of ~4 s and combine them.
Return CheckResult("audio", score, confidence, [Hebrew reason]). If the model or its packages are
unavailable, return fake_score=None with an error, never raise. Load the model once and reuse it.
Add any packages to requirements.txt. Add tests in tests/ that mock the model (no downloads in tests).
Keep the total extra time under 20 seconds per video on CPU.
```

## משימה 2: רמזים מהמטא-דאטה (שכבה 2)

```
Read AGENTS.md first. Extend checker/check_source.py to collect extra hints from media.metadata
(the ffprobe JSON): encoder / handler names, creation software tags, resolution, frame rate, and
whether the file looks re-encoded by a messaging app. Put them in details and add at most one short
Hebrew reason that explains what they mean and that metadata is easy to fake.
Do not produce a fake_score (keep None). Add unit tests with sample ffprobe dictionaries.
```

## משימה 3: עוד דפוסי הונאה (שכבה 5) ✅

```
Read AGENTS.md first. Improve checker/check_content.py find_patterns():
1. Handle Hebrew prefixes (ו, ה, ב, ל, מ, ש, כ) so words still match with a prefix.
2. Add pattern groups for: fake government or bank messages, prize or lottery wins,
   romance or "send me money" requests, and fake celebrity endorsements.
3. Avoid obvious false positives on everyday speech; add tests for both scam and innocent texts.
Keep find_patterns() a pure function. Do not change the scoring thresholds in judge.py.
```

## משימה 4: כיול השופט (אחרי שיש לפחות 20 סרטונים בבדיקה) ⏸️

```
Read AGENTS.md first. I ran `python run_tests.py` and pasted results.csv below.
Suggest new thresholds in checker/judge.py that keep false alarms on real videos at zero and catch
as many fakes as possible. Explain each change in the PR description with the numbers before and
after. Update tests/test_judge.py so it still passes.
[paste results.csv here]
```

## משימה 5: גלריית תמונות מפתח עם כפתורי חיפוש ✅

```
Read AGENTS.md first. In app.py, after a check, show the keyframes from the source check
(results["source"].details["keyframes"]) in a gr.Gallery, with short Hebrew instructions and
links to Google Lens (https://lens.google.com/) and TinEye (https://tineye.com/) so the user can
reverse-search them. Keyframes are deleted by cleanup(), so copy them to a temp folder that is
cleaned up on the next run. Keep the interface right-to-left and simple.
```

## משימה 6: מהירות (מטרה: פחות מ-60 שניות לבדיקה)

```
Read AGENTS.md first. Measure how long each check takes (add timing to CheckResult.details).
Then make the slowest step faster without losing accuracy: for example a smaller Whisper model
for long videos, transcribing only the first 60 seconds, or fewer keyframes. Report before/after
timings in the PR description.
```

## משימה 7: טביעת אצבע של הקובץ, בלי מודל (ניסיוני) ✅

```
Read AGENTS.md first. Add an experimental check (checker/check_fingerprint.py, no model) that reads
media.metadata (ffprobe) and looks for hints of AI video tools: an exact length that generators offer
(4, 5, 6, 8, 10, 12, 15 s), 24 fps, or an AI tool name in the file tags. No hint = None (no information).
Register it in pipeline.EXPERIMENTAL so the judge never sees it, save the raw numbers in results.csv,
and measure it on tests/labels.csv with the benchmark workflow. Report the numbers in the PR.
```
