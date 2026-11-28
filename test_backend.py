"""Run with:  python -m pytest -q   (or  python tests/test_backend.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from backend.clustering import cluster_students, elbow_data
from backend.data_processing import clean_data, feature_candidates, load_data
from backend.models import train_and_evaluate
from backend.risk import explain_prediction, recommendations, risk_level, score_students

DATA = Path(__file__).resolve().parents[1] / "data" / "sample_students.csv"


def sample():
    return clean_data(load_data(DATA))[0]


def features_of(df):
    return feature_candidates(df)[0]


def test_leaky_columns_detected():
    safe, leaky = feature_candidates(sample())
    assert "Final_Exam" in leaky and "Final_Exam" not in safe and "At_Risk" not in safe


def test_cleaning():
    raw = pd.DataFrame({"Student_ID": ["a", "a", "b", "c"], "At_Risk": [1, 1, 2, 0],
                        "Attendance": [50, 50, 60, None]})
    out, rep = clean_data(raw)
    assert list(out["Student_ID"]) == ["a", "c"]
    assert rep["duplicates_removed"] == 1 and out["Attendance"].notna().all()


def test_models_learn_something():
    df = sample()
    res = train_and_evaluate(df, features_of(df))
    assert set(res["results"].index) == {"Logistic Regression", "Decision Tree", "Random Forest"}
    assert res["results"]["ROC AUC"].max() > 0.8
    assert res["results"]["Recall"].max() > 0.6


def test_too_few_students_rejected():
    df = sample().head(20)
    try:
        train_and_evaluate(df, features_of(df))
        assert False
    except ValueError:
        pass


def test_risk_levels():
    assert [risk_level(p) for p in (0.1, 0.4, 0.9)] == ["Low", "Medium", "High"]


def test_scoring_and_explanation():
    df = sample()
    feats = features_of(df)
    res = train_and_evaluate(df, feats)
    scored = score_students(df, res["models"][res["best"]], feats)
    assert scored["Risk_Probability"].is_monotonic_decreasing and len(scored) == len(df)
    vals = {f: float(df[f].median()) for f in feats}
    assert len(explain_prediction(res["models"]["Logistic Regression"], feats, vals)) == len(feats)


def test_weak_student_is_riskier_than_strong_student():
    df = sample()
    feats = features_of(df)
    res = train_and_evaluate(df, feats)
    model = res["models"]["Logistic Regression"]
    weak = pd.DataFrame([{f: df[f].quantile(0.05) for f in feats}])[feats]
    strong = pd.DataFrame([{f: df[f].quantile(0.95) for f in feats}])[feats]
    assert model.predict_proba(weak)[0, 1] > model.predict_proba(strong)[0, 1]


def test_recommendations():
    assert len(recommendations({"Attendance": 50, "Quiz_Avg": 30})) == 2
    assert recommendations({"Attendance": 95}) == []


def test_clustering():
    df = sample()
    feats = features_of(df)
    cl = cluster_students(df, feats, 3)
    assert len(cl["labels"]) == len(df) and len(cl["profile"]) == 3
    assert len(elbow_data(df, feats, 2, 4)) == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
