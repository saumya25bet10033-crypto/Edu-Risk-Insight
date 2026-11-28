"""Matplotlib / Seaborn figures for EduRisk Insight."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

matplotlib.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, RED, GREEN = "#4c78a8", "#f58518", "#e45756", "#54a24b"


def class_balance(df, target):
    counts = df[target].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    bars = ax.bar(["Not at risk", "At risk"], counts.values, color=[GREEN, RED])
    ax.bar_label(bars)
    ax.set(title="Class balance", ylabel="Students")
    fig.tight_layout()
    return fig


def feature_by_risk(df, feature, target):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    data = df.assign(Group=df[target].map({0: "Not at risk", 1: "At risk"}))
    sns.boxplot(data=data, x="Group", y=feature, order=["Not at risk", "At risk"],
                palette=[GREEN, RED], hue="Group", legend=False, ax=ax)
    ax.set_title(f"{feature} by risk group")
    fig.tight_layout()
    return fig


def histogram(series, title, bins=15):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(series, bins=bins, color=BLUE, edgecolor="white")
    ax.axvline(series.mean(), color="red", ls="--", label=f"Mean {series.mean():.1f}")
    ax.set(title=title, ylabel="Students")
    ax.legend()
    fig.tight_layout()
    return fig


def heatmap(corr):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax,
                annot_kws={"size": 8})
    ax.set_title("Correlation heatmap")
    fig.tight_layout()
    return fig


def model_comparison(results):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
    fig, ax = plt.subplots(figsize=(8, 4))
    x, w = np.arange(len(metrics)), 0.26
    for i, name in enumerate(results.index):
        ax.bar(x + (i - 1) * w, results.loc[name, metrics], w, label=name)
    ax.set_xticks(x, metrics)
    ax.set(ylim=(0, 1.05), title="Model comparison on the test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def confusion_plot(cm, title):
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Pred safe", "Pred risk"], yticklabels=["True safe", "True risk"])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def roc_plot(curves):
    fig, ax = plt.subplots(figsize=(5, 4))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def importance_plot(series, title):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    colors = [RED if v > 0 else GREEN for v in series.values] if (series < 0).any() else BLUE
    ax.barh(series.index, series.values, color=colors)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def elbow_plot(elbow):
    fig, ax1 = plt.subplots(figsize=(6, 3.8))
    ax1.plot(elbow["k"], elbow["Inertia"], "o-", color=BLUE)
    ax1.set(xlabel="Number of clusters (k)", ylabel="Inertia (lower = tighter)")
    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["Silhouette"], "s--", color=ORANGE)
    ax2.set_ylabel("Silhouette (higher = better)")
    ax1.set_title("Choosing k")
    fig.tight_layout()
    return fig


def cluster_scatter(coords, labels):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", alpha=0.75, s=30)
    ax.legend(*sc.legend_elements(), title="Cluster", loc="best", fontsize=8)
    ax.set(title="Learner clusters (PCA view)", xlabel="Component 1", ylabel="Component 2")
    fig.tight_layout()
    return fig


def risk_bar(p, low=0.33, high=0.66):
    fig, ax = plt.subplots(figsize=(6, 1.3))
    ax.barh([0], [low], color=GREEN, alpha=0.5)
    ax.barh([0], [high - low], left=low, color="#ffd54f", alpha=0.6)
    ax.barh([0], [1 - high], left=high, color=RED, alpha=0.5)
    ax.axvline(p, color="black", lw=3)
    ax.text(min(max(p, 0.04), 0.96), 0.55, f"{p:.0%}", ha="center", fontweight="bold")
    ax.set(xlim=(0, 1), ylim=(-0.5, 0.9), yticks=[], title="Risk probability")
    fig.tight_layout()
    return fig


def probability_hist(probs, low=0.33, high=0.66):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.hist(probs, bins=20, color=BLUE, edgecolor="white")
    ax.axvline(low, color="orange", ls="--")
    ax.axvline(high, color="red", ls="--")
    ax.set(title="Distribution of risk probabilities", xlabel="Risk probability", ylabel="Students")
    fig.tight_layout()
    return fig
