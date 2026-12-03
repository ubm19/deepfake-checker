"""בדיקות להורדה מקישור. רצות בלי אינטרנט: הן בודקות רק את הלוגיקה סביב ההורדה."""
import pytest

from checker.fetch import FetchError, download, friendly_error, is_url


def test_is_url():
    assert is_url("https://www.tiktok.com/@a/video/1")
    assert is_url("  http://x.com/a/status/1  ")
    assert not is_url("tiktok.com/abc")
    assert not is_url("שלום")
    assert not is_url("")
    assert not is_url(None)


def test_download_rejects_non_url_without_network():
    with pytest.raises(FetchError) as info:
        download("זה לא קישור")
    assert "https://" in str(info.value)


def test_friendly_errors_are_hebrew():
    assert "התחברות" in friendly_error("ERROR: [instagram] abc: This content is private, login required")
    assert "נמחק" in friendly_error("ERROR: HTTP Error 404: Not Found")
    assert "הפוסט" in friendly_error("ERROR: Unsupported URL: https://example.com")
    assert "לא הצלחנו" in friendly_error("something strange")


def test_app_run_without_input_asks_for_link():
    gradio = pytest.importorskip("gradio")  # noqa: F841  (ב-GitHub Actions אין gradio, אז מדלגים)
    import app

    report, frames, _ = app.run("", None)
    assert "קישור" in report
    assert frames == []  # אין סרטון, אז אין תמונות לגלריה
    report, frames, _ = app.run("לא קישור", None)
    assert "⚠️" in report
    assert frames == []


def test_youtube_bot_check_is_a_block_not_a_private_video():
    # ההודעה האמיתית של yt-dlp כשיוטיוב חוסם שרתים (סבב 8: כל 10 הקישורים של יוטיוב נפלו כך)
    msg = friendly_error("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you're not a bot. "
                         "Use --cookies-from-browser or --cookies for the authentication.")
    assert "יוטיוב חוסם" in msg
    assert "פרטי" not in msg  # הסרטון לא פרטי: אסור לבלבל את המשתמש
    assert "העלאת קובץ" in msg  # מציעים להעלות את הקובץ
    # עם גרש מעוקל (’), כמו שיוטיוב כותב לפעמים
    assert "יוטיוב חוסם" in friendly_error("ERROR: [youtube] x: Sign in to confirm you’re not a bot")


def test_too_many_requests_is_a_block():
    msg = friendly_error("ERROR: [TikTok] 123: HTTP Error 429: Too Many Requests")
    assert msg.startswith("האתר חוסם")


def test_friendly_error_no_video_in_post():
    msg = friendly_error("ERROR: [twitter] 123: No video could be found in this tweet")
    assert "לא מצאנו סרטון בפוסט" in msg
