"""Train and compare classifiers that predict At_Risk."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from backend.data_processing import TARGET


def build_models(max_depth=4, seed=42):
    """Three models: one linear (explainable), one tree, one ensemble.

    class_weight='balanced' stops the model from ignoring the minority
    (at-risk) class, which matters because at-risk students are few.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=max_depth, class_weight="balanced", random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=max_depth + 2, class_weight="balanced",
            random_state=seed),
    }


def train_and_evaluate(df, features, target=TARGET, test_size=0.25, max_depth=4, seed=42):
    """Split the data, train all models, return metrics and fitted objects."""
    if not features:
        raise ValueError("Select at least one feature column.")
    if len(df) < 40:
        raise ValueError("Need at least 40 students to train and test models.")
    counts = df[target].value_counts()
    if len(counts) < 2 or counts.min() < 5:
        raise ValueError("Need at least 5 students in each class (at risk / not at risk).")

    X, y = df[features], df[target].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)
    folds = int(min(5, y_tr.value_counts().min()))

    rows, fitted, probas, matrices, curves = [], {}, {}, {}, {}
    for name, model in build_models(max_depth, seed).items():
        cv_f1 = np.nan
        if folds >= 2:
            cv_f1 = cross_val_score(clone(model), X_tr, y_tr, cv=folds, scoring="f1").mean()
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, proba)
        auc = roc_auc_score(y_te, proba)

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, zero_division=0),
            "Recall": recall_score(y_te, pred, zero_division=0),
            "F1": f1_score(y_te, pred, zero_division=0),
            "ROC AUC": auc,
            "CV F1 (train)": cv_f1,
        })
        fitted[name], probas[name] = model, proba
        matrices[name] = confusion_matrix(y_te, pred, labels=[0, 1])
        curves[name] = (fpr, tpr, auc)

    results = pd.DataFrame(rows).set_index("Model").round(3)
    best = results.sort_values(["F1", "ROC AUC"], ascending=False).index[0]

    rf = fitted["Random Forest"]
    lr = fitted["Logistic Regression"].named_steps["clf"]
    return {
        "results": results, "best": best, "models": fitted, "probas": probas,
        "confusion": matrices, "roc": curves, "features": list(features),
        "importance_rf": pd.Series(rf.feature_importances_, index=features).sort_values(),
        "coef_lr": pd.Series(lr.coef_[0], index=features).sort_values(),
        "X_train": X_tr, "X_test": X_te, "y_train": y_tr, "y_test": y_te,
    }
