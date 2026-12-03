"""בדיקות לגלריית תמונות המפתח (checker/gallery.py). בלי אינטרנט, בלי סרטונים ובלי gradio."""
import os
import time

import pytest

from checker import gallery, pipeline
from checker.types import CheckResult, Media


def _frames(folder, n=3):
    """יוצר n קבצי 'תמונה' קטנים (התוכן לא משנה להעתקה)."""
    paths = []
    for i in range(n):
        path = folder / f"frame_{i}.jpg"
        path.write_bytes(b"jpg-%d" % i)
        paths.append(str(path))
    return paths


def test_copy_keyframes_copies_in_order(tmp_path):
    (tmp_path / "src").mkdir()
    src = _frames(tmp_path / "src")
    dest = tmp_path / "run_1"  # עוד לא קיימת: copy_keyframes יוצרת אותה
    copied = gallery.copy_keyframes(src, str(dest))
    assert [os.path.basename(p) for p in copied] == ["frame_01.jpg", "frame_02.jpg", "frame_03.jpg"]
    assert open(copied[2], "rb").read() == b"jpg-2"


def test_copy_keyframes_skips_missing_files_and_never_raises(tmp_path):
    src = _frames(tmp_path, n=2)
    copied = gallery.copy_keyframes([src[0], str(tmp_path / "gone.jpg"), src[1]], str(tmp_path / "d"))
    assert len(copied) == 2
    assert gallery.copy_keyframes([], str(tmp_path / "e")) == []
    assert gallery.copy_keyframes(None, str(tmp_path / "e")) == []
    # יעד שהוא קובץ ולא תיקייה: אין גלריה, אבל גם אין שגיאה
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    assert gallery.copy_keyframes(src, str(blocker)) == []


def test_list_frames_sorted_and_missing_folder(tmp_path):
    for name in ("frame_02.jpg", "frame_10.jpg", "frame_01.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    names = [os.path.basename(p) for p in gallery.list_frames(str(tmp_path))]
    assert names == ["frame_01.jpg", "frame_02.jpg", "frame_10.jpg"]
    assert gallery.list_frames(str(tmp_path / "nothing_here")) == []


def test_clear_old_runs_keeps_recent_folders(tmp_path):
    old = tmp_path / "run_old"
    new = tmp_path / "run_new"
    old.mkdir()
    new.mkdir()
    (old / "frame_01.jpg").write_bytes(b"x")
    hour_ago = time.time() - 3600
    os.utime(old, (hour_ago, hour_ago))

    gallery.clear_old_runs(str(tmp_path), keep_seconds=60)

    assert not old.exists()  # בדיקה קודמת: נמחקה
    assert new.exists()  # אולי של משתמש אחר שבדיוק סיים: נשארת


def test_clear_old_runs_without_folder_does_not_raise(tmp_path):
    gallery.clear_old_runs(str(tmp_path / "never_created"))


def test_new_run_path_is_new_and_not_created(tmp_path):
    a = gallery.new_run_path(str(tmp_path))
    b = gallery.new_run_path(str(tmp_path))
    assert a != b
    assert os.path.dirname(a) == str(tmp_path)
    assert not os.path.exists(a)


def test_gallery_items_have_hebrew_captions():
    assert gallery.gallery_items(["a.jpg", "b.jpg"]) == [("a.jpg", "תמונה 1"), ("b.jpg", "תמונה 2")]
    assert gallery.gallery_items([]) == []


@pytest.fixture
def fake_pipeline(tmp_path, monkeypatch):
    """pipeline.analyze בלי ffmpeg ובלי מודלים: תמונות מפתח מזויפות, ו-cleanup שבאמת מוחק אותן."""
    workdir = tmp_path / "work"
    workdir.mkdir()
    keyframes = _frames(workdir)

    def fake_cleanup(media):
        for path in keyframes:
            os.remove(path)

    def fake_source(media):
        return CheckResult("source", None, 0.0, ["מקור"], details={"keyframes": list(media.keyframes)})

    monkeypatch.setattr(pipeline, "prepare",
                        lambda path: Media(video_path=path, workdir=str(workdir), keyframes=keyframes))
    monkeypatch.setattr(pipeline, "cleanup", fake_cleanup)
    monkeypatch.setattr(pipeline, "decide", lambda results: "verdict")
    monkeypatch.setattr(pipeline, "CHECKS", {"source": fake_source})
    monkeypatch.delenv("EXPERIMENTAL_CHECKS", raising=False)
    return keyframes


def test_analyze_copies_keyframes_before_cleanup(tmp_path, fake_pipeline):
    frames_dir = str(tmp_path / "gallery" / "run_x")
    verdict, results = pipeline.analyze("x.mp4", frames_dir=frames_dir)
    assert verdict == "verdict"
    assert not any(os.path.exists(p) for p in fake_pipeline)  # המקור נמחק (פרטיות)
    assert len(gallery.list_frames(frames_dir)) == 3  # אבל ההעתקים לגלריה נשארו


def test_analyze_without_frames_dir_copies_nothing(tmp_path, fake_pipeline):
    pipeline.analyze("x.mp4")
    assert not (tmp_path / "gallery").exists()


def test_analyze_without_source_check_still_works(tmp_path, monkeypatch):
    # סרטון מדומה. צריך בו לפחות תמונה אחת: בלי תמונה ובלי קול pipeline אומר "זה לא סרטון"
    monkeypatch.setattr(pipeline, "prepare",
                        lambda path: Media(video_path=path, workdir=str(tmp_path), keyframes=["frame_0.jpg"]))
    monkeypatch.setattr(pipeline, "cleanup", lambda media: None)
    monkeypatch.setattr(pipeline, "decide", lambda results: "verdict")
    monkeypatch.setattr(pipeline, "CHECKS", {"image": lambda m: CheckResult("image", 0.1)})
    monkeypatch.delenv("EXPERIMENTAL_CHECKS", raising=False)
    verdict, _ = pipeline.analyze("x.mp4", frames_dir=str(tmp_path / "run_y"))
    assert verdict == "verdict"
    assert gallery.list_frames(str(tmp_path / "run_y")) == []


def test_app_run_shows_gallery_after_check(tmp_path, monkeypatch):
    pytest.importorskip("gradio")  # ב-GitHub Actions אין gradio, אז מדלגים
    import app

    monkeypatch.setattr(app.gallery, "clear_old_runs", lambda: None)  # לא נוגעים בתיקיית הזמניים האמיתית
    frames = _frames(tmp_path, n=2)

    def fake_analyze_url(url, frames_dir=None):
        gallery.copy_keyframes(frames, frames_dir)  # כמו ש-pipeline עושה לפני המחיקה
        return "verdict", {}

    monkeypatch.setattr(app, "analyze_url", fake_analyze_url)
    monkeypatch.setattr(app, "to_markdown", lambda verdict, results: "דוח")
    monkeypatch.setattr(app.gallery, "new_run_path", lambda: str(tmp_path / "run_z"))

    report, items, box = app.run("https://www.tiktok.com/@a/video/1")
    assert report == "דוח"
    assert [caption for _, caption in items] == ["תמונה 1", "תמונה 2"]
    assert box["visible"] is True
