"""Risk scoring, explanations and rule-based advice."""
import numpy as np
import pandas as pd


def risk_level(p, low=0.33, high=0.66):
    if p >= high:
        return "High"
    if p >= low:
        return "Medium"
    return "Low"


def score_students(df, model, features, low=0.33, high=0.66):
    """Add Risk_Probability and Risk_Level, sorted from most to least risky."""
    out = df.copy()
    out["Risk_Probability"] = model.predict_proba(df[features])[:, 1].round(3)
    out["Risk_Level"] = [risk_level(p, low, high) for p in out["Risk_Probability"]]
    return out.sort_values("Risk_Probability", ascending=False).reset_index(drop=True)


def explain_prediction(lr_pipeline, features, values):
    """Which inputs push THIS student towards (+) or away from (-) risk.

    Uses the logistic regression: contribution = coefficient x standardised value.
    """
    scaler = lr_pipeline.named_steps["scale"]
    clf = lr_pipeline.named_steps["clf"]
    x = np.array([values[f] for f in features], dtype=float)
    z = (x - scaler.mean_) / scaler.scale_
    table = pd.DataFrame({"Feature": features, "Value": x,
                          "Contribution": (clf.coef_[0] * z).round(3)})
    return table.sort_values("Contribution", ascending=False).reset_index(drop=True)


# Example rules (feature, "<", threshold, advice). Teachers should tune these.
RULES = [
    ("Attendance", "<", 75, "Attendance is below 75%: contact the student and find out what is stopping them from attending."),
    ("Study_Hours", "<", 8, "Very few weekly study hours: help the student build a weekly study timetable."),
    ("LMS_Logins", "<", 8, "Low LMS activity: send reminders about course materials and deadlines."),
    ("Forum_Posts", "<", 1, "No forum participation: invite the student to a peer-learning or doubt-clearing group."),
    ("Assignment_Avg", "<", 50, "Weak assignment scores: offer feedback sessions on submitted work."),
    ("Quiz_Avg", "<", 50, "Weak quiz scores: recommend practice quizzes and revision of basics."),
    ("Midterm_Marks", "<", 40, "Low midterm marks: arrange remedial classes before the final exam."),
    ("Previous_GPA", "<", 5.5, "Low previous GPA: connect the student with a mentor or academic counsellor."),
]


def recommendations(values, rules=RULES):
    """Return the advice lines whose condition matches this student."""
    advice = []
    for feature, op, limit, text in rules:
        if feature in values and op == "<" and values[feature] < limit:
            advice.append(text)
    return advice
