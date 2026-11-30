"""בדיקות לבדיקת התמונה (check_image): מפתחות חסרים, שגיאות, והזיכרון שחוסך במכסה.
בלי אינטרנט: במקום Sightengine יש פונקציה מזויפת שסופרת כמה פעמים קראו לה."""
import json

import pytest

from checker import check_image
from checker.types import Media


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("SIGHTENGINE_API_USER", "user")
    monkeypatch.setenv("SIGHTENGINE_API_SECRET", "secret")
    monkeypatch.delenv("SIGHTENGINE_CACHE", raising=False)


def _media(tmp_path, n=2):
    frames = []
    for i in range(n):
        path = tmp_path / f"frame_{i}.jpg"
        path.write_bytes(f"fake image {i}".encode())  # תוכן שונה = טביעת אצבע שונה
        frames.append(str(path))
    return Media(video_path="x.mp4", workdir=str(tmp_path), keyframes=frames)


class FakeSightengine:
    """מחזירה ציון קבוע לכל תמונה וסופרת קריאות."""

    def __init__(self, scores):
        self.scores = scores
        self.calls = 0

    def __call__(self, path, user, secret):
        self.calls += 1
        return self.scores[path.rsplit("_", 1)[1]]


SCORES = {"0.jpg": 0.3, "1.jpg": 0.7}


def test_missing_keys_gives_no_score(tmp_path, monkeypatch):
    monkeypatch.delenv("SIGHTENGINE_API_USER", raising=False)
    result = check_image.check(_media(tmp_path))
    assert result.fake_score is None and result.error == "missing SIGHTENGINE keys"


def test_cache_saves_quota_on_second_run(tmp_path, monkeypatch, keys):
    cache = tmp_path / "cache" / "sightengine.json"
    monkeypatch.setenv("SIGHTENGINE_CACHE", str(cache))
    fake = FakeSightengine(SCORES)
    monkeypatch.setattr(check_image, "_score_frame", fake)

    first = check_image.check(_media(tmp_path))
    second = check_image.check(_media(tmp_path))

    assert fake.calls == 2  # רק בפעם הראשונה פנינו ל-Sightengine
    assert first.fake_score == second.fake_score == pytest.approx(0.5)
    assert second.details["from_cache"] == 2
    assert len(json.loads(cache.read_text())) == 2  # נשמרו רק מספרים, לפי טביעת אצבע


def test_without_cache_every_run_calls_sightengine(tmp_path, monkeypatch, keys):
    fake = FakeSightengine(SCORES)
    monkeypatch.setattr(check_image, "_score_frame", fake)
    check_image.check(_media(tmp_path))
    check_image.check(_media(tmp_path))
    assert fake.calls == 4


def test_errors_are_not_cached_and_not_repeated(tmp_path, monkeypatch, keys):
    cache = tmp_path / "sightengine.json"
    monkeypatch.setenv("SIGHTENGINE_CACHE", str(cache))

    def over_limit(path, user, secret):
        raise RuntimeError("Daily usage limit reached")

    monkeypatch.setattr(check_image, "_score_frame", over_limit)
    result = check_image.check(_media(tmp_path))
    assert result.fake_score is None
    assert result.error == "Daily usage limit reached"  # פעם אחת, לא פעמיים
    assert not cache.exists()

    fake = FakeSightengine(SCORES)  # למחרת המכסה מתחדשת
    monkeypatch.setattr(check_image, "_score_frame", fake)
    assert check_image.check(_media(tmp_path)).fake_score == pytest.approx(0.5)
    assert fake.calls == 2


def test_broken_cache_file_is_ignored(tmp_path, monkeypatch, keys):
    cache = tmp_path / "sightengine.json"
    cache.write_text("this is not json")
    monkeypatch.setenv("SIGHTENGINE_CACHE", str(cache))
    monkeypatch.setattr(check_image, "_score_frame", FakeSightengine(SCORES))
    assert check_image.check(_media(tmp_path)).fake_score == pytest.approx(0.5)
