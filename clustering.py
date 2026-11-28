"""Group students into learner profiles with K-Means."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from backend.data_processing import TARGET


def elbow_data(df, features, k_min=2, k_max=8, seed=42):
    """Inertia and silhouette for several k, to help choose the number of clusters."""
    X = StandardScaler().fit_transform(df[features])
    rows = []
    for k in range(k_min, min(k_max, len(df) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "Inertia": km.inertia_,
                     "Silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def cluster_students(df, features, k=3, seed=42):
    """Cluster students; return labels, 2-D PCA coordinates and a profile table."""
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features])
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    labels = km.labels_

    coords = PCA(n_components=2, random_state=seed).fit_transform(X)
    work = df.copy()
    work["Cluster"] = labels

    profile = work.groupby("Cluster")[features].mean().round(2)
    profile.insert(0, "Students", work.groupby("Cluster").size())
    if TARGET in work.columns:
        profile["At-risk rate %"] = (work.groupby("Cluster")[TARGET].mean() * 100).round(1)

    z = (work.groupby("Cluster")[features].mean() - df[features].mean()) / df[features].std(ddof=0)
    descriptions = {}
    for c in z.index:
        highs = z.loc[c][z.loc[c] > 0.5].sort_values(ascending=False).index[:2].tolist()
        lows = z.loc[c][z.loc[c] < -0.5].sort_values().index[:2].tolist()
        parts = []
        if highs:
            parts.append("high " + ", ".join(highs))
        if lows:
            parts.append("low " + ", ".join(lows))
        descriptions[c] = "; ".join(parts) if parts else "close to the class average"

    return {"labels": labels, "coords": coords, "profile": profile,
            "descriptions": descriptions,
            "silhouette": float(silhouette_score(X, labels))}
