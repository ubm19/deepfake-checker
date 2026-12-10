# משימות מוכנות לסוכנים

איך משתמשים: סוכן הקוד (משימה מתוזמנת של Claude, או Codex במחשב) לוקח משימה אחת מכאן,
כותב את הקוד על ענף נפרד ופותח Pull Request. בודקים בגיטהאב שיש וי ירוק, קוראים את התיאור, ורק אז ממזגים.
משימה שהסתיימה מסמנים ב-✅ בכותרת שלה, כדי שהסוכן לא ייקח אותה שוב.
משימה אחת בכל פעם לכל קובץ, כדי ששני סוכנים לא ישנו את אותו קוד במקביל.
משימה שמסומנת ב-⏸️ היא ידנית: הסוכן לא לוקח אותה.

**סדר עדיפות לסוכן הלילה:** 9, 2, 11, 6

**הכיוון (דצמבר 2026):** הכול עצמאי ומתמטי. בלי מודלים מאומנים, בלי הורדות ובלי שירותים חיצוניים
(ראו "Direction" ב-AGENTS.md). כל רמז חדש מתחיל כבדיקה ניסיונית שנמדדת, ורק אחר כך מקבל ציון.

---

## משימה 0: הקשר מהקישור (תאריך הפוסט וסימוני AI) ✅

נעשה ב-PR "Read the post behind a link": כשמדביקים קישור, האפליקציה קוראת את תאריך הפרסום
ואת הכותרת, התיאור והתגיות של הפוסט. פוסט ישן מקבל אזהרת הקשר, וסימון #ai בפוסט מדליק צהוב.

---

## משימה 1: בדיקת קול משובט (שכבה 4) ⏸️

מושהה: היא משתמשת במודל מוכן מ-Hugging Face, וזה נגד הכיוון העצמאי. במקומה: משימה 11.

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

## משימה 2: רמזים מהמטא-דאטה (שכבה 2) ✅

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

## משימה 6: מהירות (מטרה: פחות מ-60 שניות לבדיקה) ✅

```
Read AGENTS.md first. Measure how long each check takes (add timing to CheckResult.details).
Then make the slowest step faster without losing accuracy: for example a smaller Whisper model
for long videos, transcribing only the first 60 seconds, or fewer keyframes. Report before/after
timings in the PR description.
```

נעשה ב-PR #27: כל בדיקה נמדדת, והבדיקות הכבדות רצות אחת אחרי השנייה במקום לריב על המעבד
(חציון 36.5 ← 29.2 שניות על 60 סרטונים, אותם צבעים בדיוק). מה שנשאר הכי איטי: Smaug, כ-20 שניות לבד.

## משימה 7: טביעת אצבע של הקובץ, בלי מודל (ניסיוני) ✅

```
Read AGENTS.md first. Add an experimental check (checker/check_fingerprint.py, no model) that reads
media.metadata (ffprobe) and looks for hints of AI video tools: an exact length that generators offer
(4, 5, 6, 8, 10, 12, 15 s), 24 fps, or an AI tool name in the file tags. No hint = None (no information).
Register it in pipeline.EXPERIMENTAL so the judge never sees it, save the raw numbers in results.csv,
and measure it on tests/labels.csv with the benchmark workflow. Report the numbers in the PR.
```

## משימה 8: המנוע המתמטי, חלק 1: תנועה ✅

```
Read AGENTS.md first. Add checker/check_motion.py (experimental, numpy only, no model): read short
grayscale frame windows with ffmpeg and measure camera jitter (FFT phase correlation), volatility of
frame-to-frame change and max similarity of adjacent frames. Return fake_score=None for now, save the
raw numbers, and make run_tests.py print an AUC per number. Measure with the benchmark workflow.
```

## משימה 9: תווית ה-AI של טיקטוק ✅

```
Read AGENTS.md first. TikTok marks AI videos in its own post data (fields named aigcLabelType and
moderationAigcLabelType; 0 or missing = no label, any other number = labeled by the creator or by
TikTok). yt-dlp does not pass these fields on today. In checker/fetch.py, find a simple way to read
them for TikTok links (for example from the post JSON yt-dlp already downloads), put them in the
post dict, and in check_source.py treat a label like an #ai hashtag (at most yellow). Field names
come from third-party docs, so look for them anywhere in the JSON. Tests with sample JSON, no network.
```

## משימה 17: תווית של טיקטוק + אורך של כלי AI = אדום ✅

```
Read AGENTS.md first. In judge.py: TikTok's own AI label (source details platform_ai_flags) together
with a fingerprint hint makes a video red; each alone stays yellow. Measured on 104 videos: the label
was on 8 of 13 TikTok fakes and on no real video. Confirm with the benchmark that real videos stay
at 0 red.
```

## משימה 18: המוח, גרסה 3: קול ותווית טיקטוק ✅

```
Read AGENTS.md first. Add to brain.FEATURES the voice noise floor, digital silence and TikTok's AI
label (1/0), rebuild tests/brain_data.csv from the latest benchmark, retrain, and report leave-one-out,
the permutation test and old->new numbers for every group. The brain stays experimental.
```

## משימה 19: המוח, גרסה 4: לומד גם מסבב 3 ✅

```
Read AGENTS.md first. Add the checked videos of test set 3 to tests/brain_data.csv (set=set3).
In train_brain.py, test "forward in time": for every set, train only on the sets collected before it
and test on it. Retrain and save the weights. The next test set (4) is the clean test for these
weights, so do not retrain again before it has been measured. The brain stays experimental.
```

## משימה 20: המנוע המתמטי, חלק 4: הרעש של המצלמה ✅

```
Read AGENTS.md first. Add an experimental check (checker/check_noise.py, numpy only) that measures
the camera's noise on a full-resolution crop: noise strength in flat areas, how much is perfectly
clean, noise variance vs brightness (shot noise), temporal and spatial correlation of the noise and
kurtosis. Measure only (fake_score=None). Report the AUC of every number per test round, and also
for the older math numbers: which ones hold in all four rounds?
```

התוצאה (PR #28): אף מספר של רעש המצלמה לא מחזיק בכל הסבבים. הדחיסה של הרשתות מוחקת כמעט את כל
הרעש. מכל המנוע המתמטי, רק "שקט דיגיטלי בקול" מחזיק בכל ארבעת הסבבים.

## משימה 10: עוד סרטונים לבדיקה ⏸️

```
ידנית (אורי): להוסיף ל-tests/labels.csv עוד 80–100 סרטונים, כדי שיהיו בערך 150.
הכי חשוב: סרטונים אמיתיים קצרים (5–16 שניות) של אנשים רגילים, לא רק של ערוצי חדשות,
כדי שהמנוע לא ילמד "ערוץ חדשות = אמיתי" במקום "מזויף או לא".
```

## משימה 11: המנוע המתמטי, חלק 3: קול ✅

```
Read AGENTS.md first. Add checker/check_voice_math.py (experimental, numpy only, no model) on
media.audio_path: the noise floor in the quiet parts (real rooms are never fully silent), how even
the pauses are, and how steady the pitch is (autocorrelation pitch tracker, then jitter). Return
fake_score=None, save the raw numbers, and add them to run_tests.FEATURES so they get an AUC.
```

## משימה 12: המוח שלנו (אחרי משימה 10) ✅

```
Read AGENTS.md first. Combine the raw numbers (fingerprint, motion, voice) into one score with a
logistic regression written in numpy (no scikit-learn), trained on results.csv with leave-one-out
cross-validation. Save the weights as a small JSON file in the repo. Report false alarms and catches
from the cross-validation, not from the training data. Keep it experimental until the numbers hold.
```

## משימה 13: המנוע המתמטי, חלק 2: צבע, אור ו"רתיחה" ✅

```
Read AGENTS.md first. Add checker/check_color.py (experimental, numpy only, no model) with the
cues that survive social-media compression: brightness flicker, color drift, clipped and black
pixels, chroma p95, saturation, "boiling" of flat areas after camera alignment, spectrum slope,
and bits per pixel as a bias check. Also add a D3-style volatility on 32x32 thumbnails to
check_motion.py. Measure only (fake_score=None). Report the AUC on the old videos (discovery)
and separately on new videos (validation).
```

## משימה 14: טביעת האצבע מדליקה צהוב ✅

```
Read AGENTS.md first. Move the fingerprint check from pipeline.EXPERIMENTAL to CHECKS and let the
judge use it: any hint (score >= judge.FINGERPRINT) makes a video at least yellow, never red.
It was validated on new videos first (9 of 20 fakes, 0 of 26 real). Add judge tests.
```

## משימה 15: כלי מחקר: האם עוזרי AI מזהים סרטוני AI ✅

```
Read AGENTS.md first. Build eval_ai/: a fixed protocol (6 frames, Hebrew/English x neutral /
"a friend says it's fake" / "a friend says it's real", JSON answer), a Claude API provider and a
manual-answers provider, metrics (false alarms, liar's dividend, misses, unsure, sycophancy, ECE,
per language), and a runner that deletes each video right after taking frames and can resume.
```

## משימה 16: להריץ את המחקר ⏸️

```
ידנית (אורי): כשיש קרדיטים ל-API, להריץ בקולאב לפי eval_ai/README.md: קודם --limit 5, אחר כך הכול.
או בחינם: --export-frames ל-30 סרטונים, ולהעתיק תשובות ידנית מאפליקציות צ'אט.
```

## משימה 21: המוח, גרסה 5, ו"המוח הקטן" (לפני סבב 5) ✅

```
Read AGENTS.md first. Add the checked videos of test set 4 to tests/brain_data.csv (set=set4) and
retrain. Also train and save "the small brain": only brain.STABLE (the fingerprint, TikTok's AI label
and digital silence in the voice), as an experimental AFTER check (brain_small). Both are frozen
before test round 5 is collected; round 5 decides which one predicts new videos better.
Do not retrain again before round 5 has been measured.
```

## משימה 22: "מדד הניקיון", ושלושה מוחות נעולים לפני סבב 6 ✅

```
Read AGENTS.md first. Add the checked videos of test round 5 to tests/brain_data.csv (set=set5) and
retrain. Add a third rival, the "cleanliness index": the plain average of the standardized numbers
that were on the same side in all five rounds, each with a direction fixed in advance (no learning
from labels). Freeze all three (full, small, clean) before test round 6 is collected.
```

## משימה 23: המוח, גרסה 7, ודוח לפי סוג הסרטון האמיתי ✅

```
Read AGENTS.md first. Add the checked videos of test round 6 to tests/brain_data.csv (set=set6) and
retrain all three brains; they are frozen for round 7. In train_brain.py, break the leave-one-out
scores down by the kind of real video (authentic / false context / wrongly called AI, from the note
in tests/labels.csv), because a false alarm on a video people already called AI is the worst case.
```

## משימה 24: טביעת אצבע: יחס הצד של מחולל AI (נמדד בלבד) ✅

```
Read AGENTS.md first. In checker/check_fingerprint.py, measure the aspect ratio and flag 20:11
(704x1280 and its scaled copies), the 64-pixel grid of video generators, versus a camera's 16:9.
Save it in details and as a run_tests.py feature, but do not make it a hint yet: it was found after
looking at the data, so the next test rounds decide.
```

## משימה 25: ניסוח זהיר: "גם גלאים טועים" ו"דיבידנד השקרן" ✅

```
Read AGENTS.md first. Without changing any color, make the actions honest about uncertainty:
a suspicious yellow says detectors (ours too) can be wrong; a "no evidence" yellow says that
calling a video "AI" is also a claim that needs proof (real videos get dismissed by mistake);
green says "found nothing" is not proof of real; the report footer says detectors err.
```

## משימה 26: המוח מחליף את Smaug בשופט (צהוב בלבד) ✅

```
Read AGENTS.md first. Move Smaug out of the judge (keep it as an experimental check, still measured).
Run motion, color and voice as regular checks (no score of their own) and the brain as a regular
summary check that the judge sees. Alone the brain can only make a video yellow (judge.BRAIN = 0.8);
it takes Smaug's place as the "other detector" next to a visible watermark (red). Measure colors and
speed on all test videos before merging.
```

## משימה 27: האפליקציה בלי torch ✅

```
Read AGENTS.md first. Since the app no longer runs Smaug, remove requirements-smaug.txt from
requirements.txt (add numpy explicitly), and install it only in the benchmark workflow and the
Colab notebook, so Smaug is still measured. Add a test that keeps torch out of the app's install.
```

## משימה 28: טביעת אצבע: 24 פריימים בדיוק, לא 23.976 ✅

```
Read AGENTS.md first. The fps24 hint should match exactly 24 fps (what AI generators output), not
23.976 (24000/1001, the TV and film rate, also used by real broadcast clips). Measure the trade-off
on the saved benchmark results and report it.
```

## משימה 29: המוח, גרסה 8 (סבבים 1 עד 7) ✅

```
Read AGENTS.md first. Add the checked videos of test round 7 to tests/brain_data.csv (set=set7),
recompute the fingerprint values with the current rule (exactly 24 fps), add set7 to
train_brain.SET_ORDER, retrain all three brains and freeze them for round 8.
```

## משימה 30: סבב בדיקה 8 (מבחן נקי למוח גרסה 8) ✅

```
Read AGENTS.md first. Find new fact-checked videos for test round 8 (AI fakes, real videos in a false
context, real videos people wrongly called AI, Hebrew news clips), add them to tests/labels.csv with
round=8, run the benchmark on round 8 only and compare the frozen brains with Smaug.
```

## משימה 31: הודעה ברורה כשיוטיוב חוסם את השרת ✅

```
Read AGENTS.md first. When YouTube answers "Sign in to confirm you're not a bot" (it now blocks
servers, see round 8), the app wrongly tells the user the video is private or needs a login.
In checker/fetch.py friendly_error(), recognize this (and HTTP 429 "Too Many Requests") as the site
blocking our server, and suggest a link to the same video from another site or uploading the file.
Tests with sample yt-dlp error texts, no network.
```

## משימה 32: הודעת שגיאה בעברית באפליקציה ✅

```
Read AGENTS.md first. When a check fails unexpectedly, app.py shows the user the raw exception text
(usually English, sometimes with a server file path). Add checker/report.py error_markdown(exc):
FetchError is shown as is (already Hebrew), a missing uploaded file asks to upload again, anything
else gets one plain Hebrew message that says it is our fault, not a sign the video is fake.
app.py logs the technical details. Tests without gradio, no network.
```

## משימה 33: קובץ שהוא לא סרטון מקבל הודעה ברורה ✅

```
Read AGENTS.md first. A file with nothing to check (a text file, PDF, single image or a cut-off
video gives no keyframes and no audio) still runs all checks and gets a yellow "not sure", as if
something was checked. In pipeline.analyze, stop before the checks and raise NotAVideoError with a
plain Hebrew message (preprocess.NOT_A_VIDEO); keep cleanup. Show it as is in app.py and
report.error_markdown. A file with sound but no picture is still checked. Tests without videos.
```

## משימה 34: סרטון בלי אורך כתוב (הקלטה מהדפדפן) ✅

```
Read AGENTS.md first. Browser recordings (MediaRecorder WebM) have no duration in the file, so
preprocess.prepare took no keyframes; since task 33 a silent one was even called "not a video".
When the format has no duration but there is a video stream, read the last video packet timestamp
with ffprobe (no decoding, fast) and use it. Files that have a duration are unchanged. Tests: parse
mocked ffprobe output; with ffmpeg, a generated 3 s clip without a duration gets all keyframes.
```

## משימה 35: ההסבר של המוח מציין מה דחף את הציון לכיוון שלו ✅

```
Read AGENTS.md first. The brain's reason says "הכי השפיע: X" for the number with the largest
absolute contribution, whatever its sign. On the 251 training videos, in 42 of them X pushed the
score the other way (e.g. 59% with "file fingerprint", although the fingerprint found no hint and
lowered the score). Name the largest contribution on the score's side instead: at 50% or more what
raised the score most, below 50% what lowered it most; if there is none, say nothing. Text only:
no change to scores, weights, colors or the judge. Tests, including all rows of brain_data.csv.
```

## משימה 36: קישור או קובץ, לא שניהם (הקובץ שהועלה לא נבדק) ✅

```
Read AGENTS.md first. The app keeps the link box and the uploaded file between checks, and a link
always wins. So after checking a link, uploading a file (e.g. from WhatsApp) and clicking "בדוק"
checked the old link again, and the user took that answer for the file. In app.py, uploading a
file clears the link box and typing a link removes the file (Gradio upload/input events, which
only fire on user actions). As a safety net, checker/report.py input_problem(url, video_path)
returns a plain Hebrew message when both are given (never guess) or nothing is. Tests without
gradio for input_problem; app tests skip without gradio.
```

## משימה 37: "בדיקות שלא רצו הפעם": שלוש שורות ברורות במקום אחת מבלבלת ✅

```
Read AGENTS.md first. The report ends with "בדיקות שלא רצו הפעם: ..." for every check with an error.
It mixes three different things: checks that are not set up here (no Sightengine keys, the audio
check not written yet), checks that had nothing to look at in this video (no sound, too few
frames), and real failures. "הפעם" suggests something broke even when nothing did. In
checker/report.py, sort each error code into one of the three groups and print one short Hebrew
line per group, real failures first. Unknown codes count as real failures (never hidden). Text
only: no change to scores, colors or the judge. Tests in a new file, including one that finds every
fixed error code in checker/ and checks that it was sorted on purpose.
```

## משימה 38: סבב בדיקה 9 (מבחן נקי למוח גרסה 8 ולרמזים החדשים) ✅

```
Read AGENTS.md first. Find new fact-checked videos for test round 9 (AI fakes, celebrity deepfakes,
real videos in a false context, real videos people wrongly called AI, Hebrew news clips), add them to
tests/labels.csv with round=9, run the benchmark and compare the frozen brains (v8, not retrained),
and measure the new experimental numbers (cadence, avsync, codec) on a round none of them has seen.
```

## משימה 39: המוח, גרסה 9 (סבבים 1 עד 9) ✅

```
Read AGENTS.md first. Add the checked videos of test rounds 8 and 9 to tests/brain_data.csv
(set=set8, set9) from the benchmark of 9 Dec, add them to train_brain.SET_ORDER, retrain all three
brains and freeze them for round 10. Check that no real video gets 80% or more without another hint.
```

## משימה 41: פוסט ישן עם תווית AI: הסיבה לצבע מופיעה בדוח ✅

```
Read AGENTS.md first. For a post older than 30 days, check_source puts the date reason first, and the
judge shows only reasons[0] of each check. So an old post with TikTok's AI label (or #ai) loses the
label's reason: the red "TikTok label + AI length" shows "...if presented as today's news, it is a false
context" instead of "TikTok itself marks this video as AI", and the yellow "marked as AI in the post"
never says which mark. In check_source, save the reason behind the score in details["score_reason"];
in judge._top_reasons, use it instead of reasons[0] when the check has a score. Text only: no change to
colors, headlines, actions, scores or thresholds. Tests without videos, including one that compares
colors and headlines with and without score_reason.
```
