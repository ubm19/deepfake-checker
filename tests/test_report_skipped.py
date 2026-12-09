"""בדיקות לשורות הקטנות בסוף הדוח: אילו בדיקות לא נתנו תשובה, ולמה. בלי אינטרנט ובלי סרטונים."""
import pathlib
import re

from checker.report import skip_kind, to_markdown
from checker.types import CheckResult, Verdict

VERDICT = Verdict("צהוב", "לא בטוח", ["סיבה"], ["פעולה"])


def failed(name, error):
    return CheckResult(name, None, 0.0, ["אין תשובה"], error=error)


def test_each_known_code_goes_to_the_right_group():
    # הקודים האמיתיים שהבדיקות מחזירות היום
    assert skip_kind("not implemented yet (TASKS.md, task 1)") == "off"  # ניתוח קול
    assert skip_kind("missing SIGHTENGINE keys") == "off"
    assert skip_kind("not installed: numpy") == "off"
    assert skip_kind("c2pa-python not installed") == "off"
    assert skip_kind("no weights") == "off"
    assert skip_kind("no audio") == "nothing"
    assert skip_kind("too few frames") == "nothing"
    assert skip_kind("no metadata") == "nothing"
    assert skip_kind("only 3 of 20 measurements") == "nothing"  # המוח, כשהתנועה והצבע לא רצו


def test_unknown_error_is_a_real_failure():
    # שגיאה שלא הכרנו לא מוסתרת כאילו הכול בסדר
    assert skip_kind("ConnectionError: timed out") == "failed"
    assert skip_kind("whisper: no internet") == "failed"
    assert skip_kind("no scores") == "failed"
    assert skip_kind("") == "failed"
    assert skip_kind(None) == "failed"


def test_every_fixed_code_in_the_checks_is_sorted_on_purpose():
    # רשת ביטחון: מי שמוסיף קוד שגיאה חדש לבדיקה (error="...") צריך להחליט לאיזו קבוצה הוא שייך.
    # אם הבדיקה הזו נכשלת: הוסיפו את הקוד ל-NOT_SET_UP או ל-NOTHING_TO_CHECK ב-checker/report.py,
    # או ל-real_failures כאן, אם זו באמת תקלה.
    real_failures = {"no scores"}  # הגלאי רץ ולא החזיר אף ציון
    root = pathlib.Path(__file__).resolve().parent.parent / "checker"
    codes = set()
    for path in root.rglob("*.py"):
        codes |= set(re.findall(r'error="([^"]*)"(?!\.join)', path.read_text(encoding="utf-8")))
    assert codes, "לא נמצאו קודי שגיאה בכלל: אולי הקבצים זזו"
    unsorted = {c for c in codes if skip_kind(c) == "failed" and c not in real_failures}
    assert not unsorted, f"קודים שלא שויכו לקבוצה: {sorted(unsorted)}"


def test_report_splits_the_three_kinds_in_order():
    results = {
        "image": failed("image", "missing SIGHTENGINE keys"),
        "voice": failed("voice", "no audio"),
        "content": failed("content", "whisper: no internet"),
        "source": CheckResult("source", 0.1, 0.5, ["נראה רגיל"]),  # בדיקה שעבדה לא מופיעה
    }
    md = to_markdown(VERDICT, results)
    failed_line = "בדיקות שנכשלו הפעם (תקלה אצלנו, לא סימן שהסרטון מזויף): ניתוח תוכן"
    nothing_line = "בדיקות שלא היה להן מה לבדוק בסרטון הזה: ניתוח קול (מתמטי)"
    off_line = "בדיקות שלא פעילות כאן: ניתוח תמונה"
    for line in (failed_line, nothing_line, off_line):
        assert line in md
    assert md.index(failed_line) < md.index(nothing_line) < md.index(off_line)  # קודם מה שהשתבש
    assert "מקור והקשר" not in md
    assert "שלא רצו" not in md  # הנוסח הישן והמבלבל
    assert "SIGHTENGINE" not in md and "whisper" not in md  # הקודים באנגלית לא מוצגים


def test_nothing_went_wrong_means_no_failure_line():
    # בלי מפתחות ובלי קול: אין שום תקלה, אז אסור שתופיע המילה "נכשלו"
    results = {"image": failed("image", "missing SIGHTENGINE keys"), "voice": failed("voice", "no audio")}
    md = to_markdown(VERDICT, results)
    assert "נכשלו" not in md and "הפעם" not in md


def test_no_skipped_checks_no_extra_lines():
    results = {"source": CheckResult("source", 0.1, 0.5, ["נראה רגיל"])}
    assert to_markdown(VERDICT, results) == to_markdown(VERDICT)
    assert "<sub>" not in to_markdown(VERDICT, results)
