"""EduRisk Insight - Student Early-Warning & Learner Profiling System.

Run with:  python -m streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.clustering import cluster_students, elbow_data
from backend.data_processing import (ID_COL, TARGET, clean_data, feature_candidates, load_data,
                                     missing_required_columns)
from backend.models import train_and_evaluate
from backend.risk import explain_prediction, recommendations, score_students
from visualizations import charts

st.set_page_config(page_title="EduRisk Insight", page_icon="🎓", layout="wide")
SAMPLE = Path(__file__).parent / "data" / "sample_students.csv"


@st.cache_data
def cached_elbow(df, features):
    return elbow_data(df, list(features))


@st.cache_data
def cached_clusters(df, features, k):
    return cluster_students(df, list(features), k)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🎓 EduRisk Insight")
source = st.sidebar.radio("Data source", ["Sample dataset (400 students)", "Upload CSV"])
uploaded = st.sidebar.file_uploader("CSV file", type="csv") if source == "Upload CSV" else None

st.sidebar.subheader("Risk levels")
low = st.sidebar.slider("Medium risk from probability", 0.05, 0.60, 0.33, 0.01)
high = st.sidebar.slider("High risk from probability", 0.40, 0.95, 0.66, 0.01)
if low >= high:
    st.sidebar.error("Medium must be lower than High. Using 0.33 and 0.66.")
    low, high = 0.33, 0.66

st.sidebar.subheader("Model settings")
test_size = st.sidebar.slider("Test set share", 0.10, 0.40, 0.25, 0.05)
depth = st.sidebar.slider("Tree depth", 2, 8, 4)

# ------------------------------------------------------------------- data
if source == "Upload CSV" and uploaded is None:
    st.title("EduRisk Insight")
    st.info(f"Upload a CSV with the columns **{ID_COL}** and **{TARGET}** (1 = at risk, 0 = not at risk) "
            "plus numeric columns such as Attendance, Study_Hours, LMS_Logins, Assignment_Avg, "
            "Quiz_Avg, Midterm_Marks, Previous_GPA.")
    st.stop()

raw = load_data(uploaded if source == "Upload CSV" else SAMPLE)
missing = missing_required_columns(raw)
if missing:
    st.error(f"Missing required column(s): {', '.join(missing)}")
    st.stop()

df, report = clean_data(raw)
if df.empty:
    st.error("No valid rows left after cleaning.")
    st.stop()

safe, leaky = feature_candidates(df)
features = st.sidebar.multiselect("Feature columns", safe, default=safe)
if leaky:
    st.sidebar.warning(f"Not offered as features (they reveal the outcome): {', '.join(leaky)}")
if not features:
    st.warning("Select at least one feature in the sidebar.")
    st.stop()

# --------------------------------------------------------------- training
signature = (int(pd.util.hash_pandas_object(df, index=True).sum()), tuple(features), test_size, depth)
if st.session_state.get("signature") != signature:
    with st.spinner("Training models..."):
        try:
            st.session_state["result"] = train_and_evaluate(df, features, TARGET, test_size, depth)
            st.session_state["signature"] = signature
        except ValueError as err:
            st.error(str(err))
            st.stop()
res = st.session_state["result"]

# -------------------------------------------------------------- dashboard
st.title("EduRisk Insight")
st.caption("Student Early-Warning & Learner Profiling System")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Students", len(df))
m2.metric("At-risk students", int(df[TARGET].sum()))
m3.metric("At-risk share", f"{df[TARGET].mean() * 100:.1f}%")
m4.metric("Best model (F1)", res["best"])

tabs = st.tabs(["Data", "Explore", "Models", "Learner clusters", "Predict a student",
                "Watchlist", "About"])

# ------------------------------------------------------------------- Data
with tabs[0]:
    st.subheader("Cleaned dataset")
    st.dataframe(df)
    st.subheader("Data-quality report")
    st.table(pd.Series(report, name="Value").to_frame())

# ---------------------------------------------------------------- Explore
with tabs[1]:
    a, b = st.columns(2)
    a.pyplot(charts.class_balance(df, TARGET))
    feat = b.selectbox("Feature to inspect", features)
    b.pyplot(charts.feature_by_risk(df, feat, TARGET))
    c, d = st.columns(2)
    c.pyplot(charts.histogram(df[feat], f"Distribution of {feat}"))
    d.pyplot(charts.heatmap(df[features + [TARGET]].corr()))
    st.subheader("Average of each feature: at risk vs not at risk")
    st.dataframe(df.groupby(TARGET)[features].mean().round(2).rename(index={0: "Not at risk", 1: "At risk"}))

# ----------------------------------------------------------------- Models
with tabs[2]:
    st.success(f"Best model by F1 score on the test set: **{res['best']}**")
    st.dataframe(res["results"])
    st.caption("For an early-warning system, **recall** matters most: it is the share of truly at-risk "
               "students that the model manages to catch.")
    st.pyplot(charts.model_comparison(res["results"]))
    left, right = st.columns(2)
    chosen = left.selectbox("Confusion matrix for", list(res["models"]), index=list(res["models"]).index(res["best"]))
    left.pyplot(charts.confusion_plot(res["confusion"][chosen], chosen))
    right.pyplot(charts.roc_plot(res["roc"]))
    i1, i2 = st.columns(2)
    i1.pyplot(charts.importance_plot(res["importance_rf"], "Random Forest: feature importance"))
    i2.pyplot(charts.importance_plot(res["coef_lr"], "Logistic Regression: coefficients (red raises risk)"))
    st.caption(f"Training students: {len(res['y_train'])}, test students: {len(res['y_test'])}.")

# --------------------------------------------------------------- Clusters
with tabs[3]:
    st.write("K-Means groups students with similar behaviour, without using the at-risk label.")
    elbow = cached_elbow(df[features], tuple(features))
    k = st.slider("Number of clusters (k)", 2, 6, 3)
    e1, e2 = st.columns(2)
    e1.pyplot(charts.elbow_plot(elbow))
    e2.dataframe(elbow.round(3))
    cl = cached_clusters(df[features + [TARGET]], tuple(features), k)
    st.metric("Silhouette score for this k", f"{cl['silhouette']:.2f}")
    st.pyplot(charts.cluster_scatter(cl["coords"], cl["labels"]))
    st.subheader("Cluster profiles (average values)")
    st.dataframe(cl["profile"])
    for cid, text in cl["descriptions"].items():
        st.write(f"**Cluster {cid}:** {text}")

# ---------------------------------------------------------------- Predict
with tabs[4]:
    st.write("Enter a student's details to estimate their risk of failing.")
    model_name = st.selectbox("Model", list(res["models"]), index=list(res["models"]).index(res["best"]),
                              key="predict_model")
    values, cols = {}, st.columns(3)
    for i, f in enumerate(features):
        lo_v, hi_v = float(df[f].min()), float(df[f].max())
        if lo_v == hi_v:
            hi_v = lo_v + 1.0
        values[f] = cols[i % 3].slider(f, lo_v, hi_v, float(df[f].median()), key=f"p_{f}")
    X_new = pd.DataFrame([values])[features]
    prob = float(res["models"][model_name].predict_proba(X_new)[0, 1])
    level = "High" if prob >= high else "Medium" if prob >= low else "Low"
    r1, r2 = st.columns(2)
    r1.metric("Risk probability", f"{prob:.0%}")
    r2.metric("Risk level", level)
    st.pyplot(charts.risk_bar(prob, low, high))

    st.subheader("What is driving this prediction?")
    expl = explain_prediction(res["models"]["Logistic Regression"], features, values)
    st.dataframe(expl)
    st.caption("Positive contribution = pushes towards risk. Negative = protective. "
               "Calculated from the Logistic Regression model.")
    st.subheader("Suggested support actions")
    advice = recommendations(values)
    if advice:
        for line in advice:
            st.write("- " + line)
    else:
        st.write("No warning rules triggered for these values.")

# -------------------------------------------------------------- Watchlist
with tabs[5]:
    wl_model = st.selectbox("Model used for scoring", list(res["models"]),
                            index=list(res["models"]).index(res["best"]), key="watch_model")
    scored = score_students(df, res["models"][wl_model], features, low, high)
    counts = scored["Risk_Level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    w1, w2, w3 = st.columns(3)
    w1.metric("High risk", int(counts["High"]))
    w2.metric("Medium risk", int(counts["Medium"]))
    w3.metric("Low risk", int(counts["Low"]))
    show = st.multiselect("Show risk levels", ["High", "Medium", "Low"], default=["High", "Medium"])
    table = scored[scored["Risk_Level"].isin(show)]
    st.dataframe(table[[ID_COL, "Risk_Probability", "Risk_Level"] + features])
    st.pyplot(charts.probability_hist(scored["Risk_Probability"], low, high))
    st.download_button("Download watchlist CSV", table.to_csv(index=False), "risk_watchlist.csv", "text/csv")
    st.caption("Scores for students that the model was trained on are optimistic. "
               "Use them to prioritise support, never as a final judgement about a student.")

# ------------------------------------------------------------------ About
with tabs[6]:
    st.markdown("""
**EduRisk Insight** predicts which students may be at risk of failing and groups learners into profiles.

* **Classification:** Logistic Regression, Decision Tree, Random Forest (compared on accuracy, precision, recall, F1 and ROC AUC).
* **Clustering:** K-Means with PCA for visualisation.
* **Explanation:** logistic-regression contributions and rule-based support suggestions.

**Responsible use:** predictions are probabilities, not facts. Use anonymised data, keep a human in the loop,
and treat the watchlist as a way to offer help early, not to label students.
""")
