"""בדיקות ל"מוח" (checker/brain.py) ולסקריפט האימון (train_brain.py). בלי סרטונים ובלי אינטרנט.

את המתמטיקה בודקים על נתונים סינתטיים שהתשובה בהם ידועה, למשל: מספר אחד שקובע לבד מי מזויף.
"""
import json
import os

import numpy as np
import pytest

import train_brain
from checker import brain, pipeline
from checker.types import CheckResult, Media

NAMES = [name for name, _l, _h in brain.FEATURES]


def synthetic(n=60, seed=0):
    """סרטונים מומצאים: המזויפים עם "דמיון יתר" גבוה יותר, וכל השאר רעש אקראי."""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for i in range(n):
        fake = i % 2
        row = {name: float(rng.uniform(0.1, 1.0)) for name in NAMES}
        row["motion_coherence"] = 0.999 if fake else 0.95
        row["motion_coherence"] -= float(rng.uniform(0, 0.004))
        row["color_bpp"] = float(rng.uniform(0.01, 0.05))
        rows.append(row)
        labels.append(fake)
    return rows, labels


def test_transform():
    assert brain.transform(None, "log") is None
    assert brain.transform(0.999, "closeness") == pytest.approx(-np.log10(0.0011))
    assert brain.transform(0.04, "sqrt") == pytest.approx(0.2)
    assert brain.transform(-2.5, "plain") == -2.5
    assert brain.transform(0.0, "log") == pytest.approx(np.log(1e-3))  # אפס לא שובר את הלוגריתם


def test_standardize_turns_missing_into_average():
    X = np.array([[1.0, 5.0], [3.0, 5.0], [np.nan, 5.0]])
    Z, mean, std = brain.standardize(X)
    assert mean[0] == pytest.approx(2.0)
    assert Z[2, 0] == 0.0  # חסר = ממוצע
    assert np.all(Z[:, 1] == 0.0)  # עמודה שלא משתנה לא מתחלקת באפס


def test_fit_learns_the_signal():
    rows, labels = synthetic()
    model = brain.train(rows, labels)
    weights = dict(zip([n for n, _l, _h in brain.ALL], model["weights"]))
    assert weights["motion_coherence"] > 1.0  # הדפוס האמיתי קיבל משקל חיובי גדול
    assert max(abs(w) for name, w in weights.items() if name != "motion_coherence") < weights["motion_coherence"]
    scores = brain.predict(model, rows)
    assert train_brain.auc(scores, labels) > 0.95


def test_leave_one_out_is_honest():
    """ברעש טהור, השאר-אחד-בחוץ לא אמור להראות הצלחה (בניגוד לבדיקה על נתוני האימון)."""
    rows, _ = synthetic()
    rng = np.random.default_rng(5)
    random_labels = [int(v) for v in rng.integers(0, 2, len(rows))]
    for row in rows:
        row["motion_coherence"] = float(rng.uniform(0.9, 0.999))
    loo = brain.leave_one_out(rows, random_labels)
    assert len(loo) == len(rows) and np.all((loo >= 0) & (loo <= 1))
    assert train_brain.auc(loo, random_labels) < 0.75


def test_control_variable_never_changes_the_score():
    """ביטים לפיקסל שמנבא מושלם את התשובה: נכנס ללמידה, אבל לא משנה את הציון."""
    rows, labels = synthetic()
    for row, y in zip(rows, labels):
        row["color_bpp"] = 0.01 if y else 0.05
    model = brain.train(rows, labels)
    a = dict(rows[0], color_bpp=0.01)
    b = dict(rows[0], color_bpp=0.05)
    assert brain.predict(model, [a])[0] == pytest.approx(brain.predict(model, [b])[0])


def test_platform_values_are_controls_only():
    assert brain.platform_values("https://www.tiktok.com/@a/video/1") == {
        "platform_tiktok": 1.0, "platform_instagram": 0.0, "platform_other": 0.0}
    assert brain.platform_values("https://x.com/a/status/1")["platform_tiktok"] == 0.0  # X = ברירת מחדל
    assert brain.platform_values("https://www.facebook.com/reel/1")["platform_other"] == 1.0
    assert brain.platform_values(None)["platform_other"] == 1.0
    assert set(brain.platform_values("x")) <= set(brain.CONTROL_NAMES)


def test_platform_that_predicts_the_answer_never_changes_the_score():
    """כמו בחיים: אם כל הזיופים מטיקטוק, המוח לא אמור ללמוד "טיקטוק = מזויף"."""
    rows, labels = synthetic()
    for row, y in zip(rows, labels):
        row.update(brain.platform_values("https://www.tiktok.com/x" if y else "https://x.com/x"))
    model = brain.train(rows, labels)
    a = dict(rows[0], **brain.platform_values("https://www.tiktok.com/x"))
    b = dict(rows[0], **brain.platform_values("https://x.com/x"))
    assert brain.predict(model, [a])[0] == pytest.approx(brain.predict(model, [b])[0])


def test_train_on_a_group_of_numbers():
    rows, labels = synthetic()
    model = brain.train(rows, labels, names=["motion_coherence", "color_flicker"])
    assert model["features"] == ["motion_coherence", "color_flicker"] + brain.CONTROL_NAMES
    assert train_brain.auc(brain.predict(model, rows), labels) > 0.95
    bad = dict(model, features=["no_such_number"] + model["features"][1:])
    with pytest.raises(ValueError):
        brain.predict(bad, rows)


def test_auc_bootstrap_and_permutation():
    assert train_brain.auc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert train_brain.auc([0.5, 0.5], [1, 0]) == 0.5
    lo, hi = train_brain.bootstrap_ci([0.9, 0.8, 0.7, 0.3, 0.2, 0.1, 0.6, 0.4], [1, 1, 1, 0, 0, 0, 1, 0], reps=200)
    assert 0.5 < lo <= hi <= 1.0
    rows, labels = synthetic(30)
    real = train_brain.auc(brain.leave_one_out(rows, labels), labels)
    assert train_brain.permutation_p(rows, labels, real, n=5) == pytest.approx(1 / 6)  # אף ערבוב לא הגיע לזה


def test_values_from_results():
    results = {
        "fingerprint": CheckResult("fingerprint", None, 0.0, ["אין רמז"]),
        "motion": CheckResult("motion", None, 0.0, ["נמדד"], details={"jitter": 0.4, "coherence": 0.99}),
        "color": CheckResult("color", None, 0.0, ["נמדד"], details={"bpp": 0.02, "boiling": None}),
    }
    values = brain.values_from_results(results)
    assert values == {"fingerprint": 0.0, "motion_jitter": 0.4, "motion_coherence": 0.99, "color_bpp": 0.02}
    with_label = dict(results, source=CheckResult("source", 0.7, 0.6, ["תווית"],
                                                  details={"platform_ai_flags": {"aigcLabelType": "2"}}))
    assert brain.values_from_results(with_label)["label_platform_ai"] == 1.0
    no_label = dict(results, source=CheckResult("source", None, 0.0, ["אין"]))
    assert brain.values_from_results(no_label)["label_platform_ai"] == 0.0
    results["fingerprint"] = CheckResult("fingerprint", None, 0.0, ["שגיאה"], error="no metadata")
    assert "fingerprint" not in brain.values_from_results(results)


def _measured_results():
    details_motion = {"jitter": 0.1, "volatility": 0.3, "coherence": 0.998, "volatility_small": 1.0}
    details_color = {"flicker": 0.004, "drift": 0.1, "bright_clip": 0.0, "dark_clip": 0.01, "chroma_p95": 20.0,
                     "saturation": 0.2, "boiling": 0.5, "spectral_slope": -2.7, "bpp": 0.02}
    details_voice = {"noise_floor": -35.0, "digital_silence": 0.02}
    return {"fingerprint": CheckResult("fingerprint", 0.6, 0.3, ["10 שניות בדיוק"]),
            "source": CheckResult("source", 0.7, 0.6, ["טיקטוק עצמה מסמנת"],
                                  details={"platform_ai_flags": {"aigcLabelType": "1"}}),
            "motion": CheckResult("motion", None, 0.0, ["נמדד"], details=details_motion),
            "color": CheckResult("color", None, 0.0, ["נמדד"], details=details_color),
            "voice": CheckResult("voice", None, 0.0, ["נמדד"], details=details_voice)}


def write_model(tmp_path):
    rows, labels = synthetic()
    path = tmp_path / "w.json"
    path.write_text(json.dumps(brain.train(rows, labels)), encoding="utf-8")
    return str(path)


def test_check_gives_a_score_and_the_top_reason(tmp_path):
    res = brain.check(_measured_results(), path=write_model(tmp_path))
    assert res.error is None and 0.0 <= res.fake_score <= 1.0
    assert res.reasons[0].startswith("הניתוח המתמטי שלנו")
    assert "מה שהכי העלה את הציון:" in res.reasons[0] or "מה שהכי הוריד את הציון:" in res.reasons[0]
    assert res.details["measured"] == len(brain.FEATURES)


def test_reason_names_what_pushed_the_score_its_way():
    # המקרה האמיתי שתוקן (משימה 35): טביעת האצבע היא המספר הכי גדול, אבל היא הורידה את הציון
    parts = [("טביעת אצבע של הקובץ", -0.65), ("רוויה", 0.4), ("הבהוב בהירות", -0.1)]
    high = brain.reason_text(0.59, parts)
    assert "59%" in high and high.endswith("מה שהכי העלה את הציון: רוויה.")
    assert "טביעת אצבע" not in high
    low = brain.reason_text(0.2, parts)
    assert "20%" in low and low.endswith("מה שהכי הוריד את הציון: טביעת אצבע של הקובץ.")


def test_reason_without_a_number_on_that_side():
    # אף מספר לא הוריד את הציון: לא כותבים כלום, ובטח לא שם ריק או מספר שהעלה אותו
    text = brain.reason_text(0.3, [("רוויה", 0.2)])
    assert text.endswith("נותן 30% שזה AI.") and "מה שהכי" not in text
    assert brain.reason_text(0.9, []).endswith("נותן 90% שזה AI.")


def test_reason_matches_the_score_on_all_training_videos():
    # עם המשקלים השמורים ו-251 הסרטונים מ-tests/brain_data.csv: מה שכתוב בהסבר באמת דחף לכיוון
    # של הציון. בנוסח הישן ("הכי השפיע" על המספר הכי גדול) זה לא נכון ב-42 מהם.
    data = os.path.join(os.path.dirname(__file__), "brain_data.csv")
    rows, _labels, _sets = train_brain.load_rows([data])
    assert len(rows) > 200  # שהבדיקה באמת רצה על הנתונים
    model = brain.load()
    for row, score in zip(rows, brain.predict(model, rows)):
        parts = brain.contributions(model, row)
        text = brain.reason_text(float(score), parts)
        if "מה שהכי" not in text:
            continue
        label = text.rsplit(": ", 1)[1].rstrip(".")
        assert (dict(parts)[label] > 0) == (score >= 0.5), text


def test_check_without_weights_or_measurements(tmp_path):
    assert brain.check(_measured_results(), path=str(tmp_path / "nothing.json")).error == "no weights"
    only_fingerprint = {"fingerprint": CheckResult("fingerprint", 0.6, 0.3, ["רמז"])}
    res = brain.check(only_fingerprint, path=write_model(tmp_path))
    assert res.fake_score is None and res.error.startswith("only 1 of")


def test_check_never_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"features": ["something_else"]}), encoding="utf-8")
    res = brain.check(_measured_results(), path=str(bad))
    assert res.fake_score is None and res.error


def test_saved_weights_match_the_features():
    """אם מוסיפים מספר ל-brain.FEATURES ושוכחים לאמן מחדש, הבדיקה הזו נכשלת."""
    model = brain.load()
    assert model is not None, "חסר checker/brain_weights.json: הריצו python train_brain.py"
    assert model["features"] == [name for name, _l, _h in brain.ALL]
    assert len(model["weights"]) == len(brain.ALL)


def test_saved_small_brain_uses_only_the_stable_numbers():
    model = brain.load(brain.SMALL_WEIGHTS_PATH)
    assert model is not None, "חסר checker/brain_weights_small.json: הריצו python train_brain.py"
    assert model["features"] == list(brain.STABLE) + brain.CONTROL_NAMES
    assert set(brain.STABLE) <= {name for name, _l, _h in brain.FEATURES}


def test_small_brain_check_has_its_own_name(tmp_path, monkeypatch):
    rows, labels = synthetic(40)
    model = brain.train(rows, labels, names=list(brain.STABLE))
    path = tmp_path / "small.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    monkeypatch.setattr(brain, "SMALL_WEIGHTS_PATH", str(path))
    results = {"motion": CheckResult("motion", None, details={k.split("_", 1)[1]: rows[1][k] for k in rows[1]
                                                               if k.startswith("motion_")}),
               "color": CheckResult("color", None, details={k.split("_", 1)[1]: rows[1][k] for k in rows[1]
                                                             if k.startswith("color_")})}
    res = brain.check_small(results)
    assert res.name == "brain_small" and res.error is None and 0 <= res.fake_score <= 1
    monkeypatch.setattr(brain, "SMALL_WEIGHTS_PATH", str(tmp_path / "missing.json"))
    missing = brain.check_small(results)
    assert missing.name == "brain_small" and missing.fake_score is None and missing.error == "no weights"


def test_clean_index_uses_fixed_directions_and_no_labels():
    """מדד הניקיון לא לומד מהתשובות: אותו מודל יוצא גם אם מערבבים את התוויות."""
    rows, labels = synthetic(40)
    model = brain.fit_clean(rows)
    assert model["signs"] == [brain.CLEAN_SIGNS[n] for n in model["features"]]
    # מה שדוחף לכיוון "נקי מדי": דמיון בין פריימים גבוה, הבהוב נמוך
    base = {name: float(np.nanmean([r.get(name, np.nan) for r in rows])) for name in model["features"]}
    clean_like = {**base, "motion_coherence": 0.9999, "color_flicker": 0.0001}
    camera_like = {**base, "motion_coherence": 0.90, "color_flicker": 0.5}
    low, high = brain.predict_clean(model, [camera_like, clean_like])
    assert high > 0.5 > low
    assert brain.predict_clean(model, [{}])[0] == 0.5  # בלי שום מדידה: באמצע בדיוק


def test_saved_clean_index_matches_the_signs():
    model = brain.load(brain.CLEAN_WEIGHTS_PATH)
    assert model is not None, "חסר checker/brain_weights_clean.json: הריצו python train_brain.py"
    assert model["features"] == list(brain.CLEAN_SIGNS)
    assert model["signs"] == [brain.CLEAN_SIGNS[n] for n in model["features"]]


def test_clean_check_never_raises_and_has_its_own_name(tmp_path, monkeypatch):
    monkeypatch.setattr(brain, "CLEAN_WEIGHTS_PATH", str(tmp_path / "missing.json"))
    res = brain.check_clean({})
    assert res.name == "brain_clean" and res.fake_score is None and res.error == "no weights"
    rows, _labels = synthetic(20)
    path = tmp_path / "clean.json"
    path.write_text(json.dumps(brain.fit_clean(rows)), encoding="utf-8")
    monkeypatch.setattr(brain, "CLEAN_WEIGHTS_PATH", str(path))
    assert brain.check_clean({}).error.startswith("only 0 of")  # אין מדידות: אין ציון
    results = {"motion": CheckResult("motion", None, details={"coherence": 0.999}),
               "color": CheckResult("color", None, details={"flicker": 0.001, "boiling": 0.1,
                                                              "bright_clip": 0.0, "spectral_slope": -2.5})}
    res = brain.check_clean(results)
    assert res.name == "brain_clean" and res.error is None and 0 < res.fake_score < 1


def test_train_brain_reads_results_csv_and_reports(tmp_path, capsys, monkeypatch):
    rows, labels = synthetic(40)
    path = tmp_path / "results.csv"
    columns = ["url", "expected", "set", "score_fingerprint", "fingerprint_ran"] + [
        n for n, _l, _h in brain.ALL if n != "fingerprint" and not n.startswith("platform_")]
    lines = [",".join(columns)]
    for i, (row, y) in enumerate(zip(rows, labels)):
        values = [f"u{i}", "מזויף" if y else "אמיתי",
                  "discovery" if i < 24 else "validation" if i < 32 else "set3",
                  "60" if y and i % 4 == 1 else "", "1"]
        values += [str(row[n]) for n in columns[5:]]
        lines.append(",".join(values))
    lines.append("u_skip,אמיתי,validation,,,,,,,,,,,,,,,,")  # סרטון שלא נבדק: מדלגים
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded, ys, sets = train_brain.load_rows([str(path)])
    assert len(loaded) == 40 and sum(ys) == 20 and sets.count("validation") == 8 and sets.count("set3") == 8
    assert loaded[1]["fingerprint"] == 0.6 and loaded[0]["fingerprint"] == 0.0

    out_path = tmp_path / "weights.json"
    small_path = tmp_path / "weights_small.json"
    monkeypatch.setattr(brain, "WEIGHTS_PATH", str(out_path))
    monkeypatch.setattr(brain, "SMALL_WEIGHTS_PATH", str(small_path))  # לא לדרוס את הקבצים האמיתיים
    clean_path = tmp_path / "weights_clean.json"
    monkeypatch.setattr(brain, "CLEAN_WEIGHTS_PATH", str(clean_path))
    train_brain.main(["--permutations", "0", str(path)])
    out = capsys.readouterr().out
    assert "השאר-אחד-בחוץ" in out and "95%" in out
    # "קדימה בזמן": כל סבב נבדק על מודל שאומן רק על הסבבים שלפניו
    assert "אימון על discovery (24) ובדיקה על validation (8)" in out
    assert "אימון על discovery + validation (32) ובדיקה על set3 (8)" in out
    assert "תנועה + צבע" in out  # בדיקה לכל קבוצת מספרים
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["trained_on"] == 40 and saved["fakes"] == 20
    small = json.loads(small_path.read_text(encoding="utf-8"))
    assert small["features"] == list(brain.STABLE) + brain.CONTROL_NAMES and small["trained_on"] == 40
    assert "יציבים (המוח הקטן)" in out and "המוח הקטן (רק המספרים היציבים)" in out
    assert "מדד הניקיון (בלי לימוד)" in out
    clean = json.loads(clean_path.read_text(encoding="utf-8"))
    assert clean["kind"] == "clean_index" and clean["features"] == list(brain.CLEAN_SIGNS)

    train_brain.main(["--dry", "--permutations", "0", str(path)])
    assert "לא שומרים" in capsys.readouterr().out


def test_brain_always_runs_after_the_other_checks_and_the_judge_sees_it(tmp_path, monkeypatch):
    """המוח רץ תמיד (גם באפליקציה), והשופט רואה אותו. המתחרים שלו רק כשמבקשים, והשופט לא רואה אותם."""
    seen = {}

    def fake_brain(results):
        seen.update(results)
        return CheckResult("brain", 0.5, 0.3, ["המוח"])

    # סרטון מדומה. צריך בו לפחות תמונה אחת: בלי תמונה ובלי קול pipeline אומר "זה לא סרטון"
    monkeypatch.setattr(pipeline, "prepare",
                        lambda path: Media(video_path=path, workdir=str(tmp_path), keyframes=["frame_0.jpg"]))
    monkeypatch.setattr(pipeline, "cleanup", lambda media: None)
    monkeypatch.setattr(pipeline, "decide", lambda results: sorted(results))
    monkeypatch.setattr(pipeline, "CHECKS", {"image": lambda m: CheckResult("image", 0.1)})
    monkeypatch.setattr(pipeline, "AFTER", {"brain": fake_brain})
    monkeypatch.setattr(pipeline, "AFTER_EXPERIMENTAL",
                        {"brain_small": lambda results: CheckResult("brain_small", 0.4)})

    monkeypatch.delenv("EXPERIMENTAL_CHECKS", raising=False)
    verdict, results = pipeline.analyze("x.mp4")
    assert results["brain"].fake_score == 0.5 and "brain_small" not in results
    assert "image" in seen  # המוח קיבל את התוצאות של שאר הבדיקות
    assert verdict == ["brain", "image"]  # השופט רואה את המוח

    monkeypatch.setenv("EXPERIMENTAL_CHECKS", "brain_small")
    verdict, results = pipeline.analyze("x.mp4")
    assert results["brain_small"].fake_score == 0.4
    assert verdict == ["brain", "image"]  # אבל לא את המתחרים שלו


def test_brain_is_regular_and_smaug_is_experimental():
    assert "brain" in pipeline.AFTER and "smaug" in pipeline.EXPERIMENTAL and "smaug" not in pipeline.CHECKS
    # המוח צריך את המספרים של המנוע המתמטי, אז הם רצים תמיד
    assert {"motion", "color", "voice", "fingerprint", "source"} <= set(pipeline.CHECKS)


def test_real_kind():
    assert train_brain.real_kind("אמיתי", "מישהו אמר שזה זיוף. נטען בטעות שזה AI") == "אמיתי שנטען בטעות שהוא AI"
    assert train_brain.real_kind("אמיתי, הקשר שקרי", "סרטון ישן") == "אמיתי בהקשר שקרי"
    assert train_brain.real_kind("אמיתי", "צילום טלפון") == "אמיתי (מקורי)"


def test_by_real_kind_report(tmp_path):
    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text("url,expected,note\n"
                          "f1,מזויף,\nf2,מזויף,\n"
                          "r1,אמיתי,צילום\n"
                          "r2,אמיתי,ראש העיר אמר שזה מזויף. נטען בטעות שזה AI\n"
                          'r3,"אמיתי, הקשר שקרי",סרטון ישן\n', encoding="utf-8")
    scores = [0.9, 0.8, 0.1, 0.85, 0.2]
    labels = [1, 1, 0, 0, 0]
    lines = train_brain.by_real_kind(scores, labels, ["f1", "f2", "r1", "r2", "r3"], str(labels_csv))
    text = "\n".join(lines)
    # הסרטון "שנטען שהוא AI" קיבל 85%: המוח טועה בדיוק כמו האנשים. את זה הדוח חייב להראות
    assert "אמיתי שנטען בטעות שהוא AI: 1 סרטונים | AUC מול הזיופים 0.50 | קיבלו 50% ומעלה: 1 | 70% ומעלה: 1" in text
    assert "אמיתי (מקורי): 1 סרטונים | AUC מול הזיופים 1.00" in text
    assert train_brain.by_real_kind(scores, labels, ["f1"] * 5, str(tmp_path / "missing.csv")) == []
