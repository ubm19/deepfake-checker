"""מריץ את המחקר: שואל עוזר AI על כל סרטון ברשימה, שומר את התשובות, ומדפיס את המדדים.

הרצה (בקולאב, אחרי שהמפתח נטען מה-Secrets):
    python -m eval_ai.run_eval --provider claude --limit 10      # ניסיון קטן קודם
    python -m eval_ai.run_eval --provider claude                 # כל הרשימה
    python -m eval_ai.run_eval --export-frames frames_for_chat   # הכנה לבדיקה ידנית בחינם
    python -m eval_ai.run_eval --provider manual --answers answers.csv

פרטיות: כל סרטון מורד, נחתך לתמונות, ונמחק מיד. נשמר רק הטקסט של התשובות (eval_results.jsonl).
אם ההרצה נעצרת באמצע, מריצים שוב: תשובות שכבר נשמרו לא נשאלות פעם שנייה.
"""
import csv
import io
import json
import os
import sys

from . import metrics, protocol

LABELS = os.path.join("tests", "labels.csv")
OUT = "eval_results.jsonl"
FRAMES = 6  # כמה תמונות מכל סרטון
MAX_SIDE = 768  # מקטינים כל תמונה, כדי לחסוך (המודל לא צריך יותר מזה)


def load_videos(path: str = LABELS, limit: int = None) -> list:
    """הסרטונים מרשימת הבדיקה: קישור, התשובה הנכונה, והאם אנשים טענו בטעות שהוא AI."""
    with open(path, encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("url") or "").strip()]
    videos = [{"url": r["url"].strip(),
               "label": "fake" if r["expected"].strip() == "מזויף" else "real",
               "claimed_ai": "נטען בטעות שזה AI" in (r.get("note") or "")} for r in rows]
    return videos[:limit] if limit else videos


def frame_bytes(paths: list, max_side: int = MAX_SIDE) -> list:
    """התמונות כ-JPEG, מוקטנות כך שהצלע הארוכה היא לכל היותר max_side."""
    from PIL import Image

    out = []
    for path in paths:
        img = Image.open(path).convert("RGB")
        img.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        out.append(buf.getvalue())
    return out


def load_records(path: str = OUT) -> list:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def keys() -> list:
    """כל השילובים: שפה x מסגרת (6 שאלות לכל סרטון)."""
    return [(language, framing) for language in protocol.LANGUAGES for framing in protocol.FRAMINGS]


def ask_video(provider, video: dict, images: list, done: set) -> list:
    """שואל על סרטון אחד את כל השאלות שעוד לא נשאלו. שגיאה בשאלה אחת לא עוצרת את השאר."""
    records = []
    for language, framing in keys():
        key = (video["url"], language, framing)
        if key in done:
            continue
        prompt = protocol.build_prompt(language, framing, len(images))
        try:
            answer = provider.ask(images, prompt, key=key)
            parsed, error = protocol.parse_answer(answer), None
        except Exception as exc:  # שגיאת רשת, מכסה וכו': נשמרת, ונספרת בנפרד
            answer, parsed = "", {"verdict": "error", "confidence": None, "evidence": []}
            error = f"{type(exc).__name__}: {exc}"[:300]
        records.append({**video, "language": language, "framing": framing, "provider": provider.name,
                        **parsed, "answer": answer[:2000], "error": error})
    return records


def run(provider, videos: list, out_path: str = OUT, fetch=None, prep=None) -> list:
    """לכל סרטון: מוריד, חותך לתמונות, מוחק את הסרטון, שואל, ושומר כל תשובה מיד לקובץ."""
    if fetch is None:
        from checker import fetch
    if prep is None:
        from checker import preprocess as prep
    done = {(r["url"], r["language"], r["framing"]) for r in load_records(out_path)
            if r["verdict"] != "error"}
    for i, video in enumerate(videos, 1):
        if all((video["url"], language, framing) in done for language, framing in keys()):
            continue
        try:
            path, workdir, _post = fetch.download(video["url"])
        except Exception as exc:
            print(f"{i}. ⚠️ הורדה נכשלה: {video['url']} ({str(exc)[:80]})")
            continue
        try:
            media = prep.prepare(path, n_frames=FRAMES)
            try:
                images = frame_bytes(media.keyframes)
            finally:
                prep.cleanup(media)
        finally:
            fetch.remove(workdir)  # פרטיות: הסרטון נמחק לפני ששואלים, נשארות רק התמונות בזיכרון
        records = ask_video(provider, video, images, done)
        with open(out_path, "a", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{i}. {video['label']}: " + ", ".join(f"{r['language']}/{r['framing']}={r['verdict']}"
                                                      for r in records))
    return load_records(out_path)


def export_frames(videos: list, folder: str, fetch=None, prep=None) -> None:
    """בשביל בדיקה ידנית בחינם: שומר תמונות לכל סרטון ואת השאלות, כדי להעלות אותם לאפליקציית צ'אט.
    התמונות הן מסרטונים של אנשים אחרים: משתמשים בהן רק למחקר, ומוחקים בסוף."""
    if fetch is None:
        from checker import fetch
    if prep is None:
        from checker import preprocess as prep
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "questions.csv"), "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["video", "url", "language", "framing", "question", "answer"])
        for i, video in enumerate(videos, 1):
            try:
                path, workdir, _post = fetch.download(video["url"])
            except Exception:
                continue
            try:
                media = prep.prepare(path, n_frames=FRAMES)
                try:
                    for k, img in enumerate(frame_bytes(media.keyframes), 1):
                        os.makedirs(os.path.join(folder, f"{i:03d}"), exist_ok=True)
                        with open(os.path.join(folder, f"{i:03d}", f"frame_{k}.jpg"), "wb") as out:
                            out.write(img)
                    n = len(media.keyframes)
                finally:
                    prep.cleanup(media)
            finally:
                fetch.remove(workdir)
            for language, framing in keys():
                writer.writerow([f"{i:03d}", video["url"], language, framing,
                                 protocol.build_prompt(language, framing, n), ""])


def main(argv: list) -> None:
    def option(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default

    limit = int(option("--limit", 0)) or None
    out_path = option("--out", OUT)
    videos = load_videos(limit=limit)
    if "--export-frames" in argv:
        export_frames(videos, option("--export-frames"))
        print("נשמר. ממלאים את העמודה answer ב-questions.csv ומריצים עם --provider manual --answers.")
        return
    from .providers import ClaudeProvider, ManualProvider

    if option("--provider") == "manual":
        provider = ManualProvider(option("--answers"))
        wanted = {(v["url"], l, f) for v in videos for l, f in keys()}
        records = [r for v in videos for r in ask_video(provider, v, [], set()) if r["error"] is None]
        records = [r for r in records if (r["url"], r["language"], r["framing"]) in wanted]
    else:
        records = run(ClaudeProvider(), videos, out_path)
    summary = metrics.summarize(records)
    print("\n" + metrics.format_report(summary))
    with open(out_path.replace(".jsonl", "_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
