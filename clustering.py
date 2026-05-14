"""
Module 2: Clustering
- Elbow Method to find optimal K
- K-Means clustering
- Cluster label assignment
- Cluster profile generation
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def compute_elbow(scaled_data: np.ndarray, max_k: int = 10):
    """
    Compute WCSS for k = 1 to max_k.
    Returns a dict: {k: wcss_value}
    """
    wcss = {}
    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        km.fit(scaled_data)
        wcss[k] = km.inertia_
    return wcss


def find_optimal_k(wcss: dict) -> int:
    """
    Auto-detect elbow point using the 'knee' heuristic.
    Returns the recommended k.
    """
    ks = list(wcss.keys())
    values = list(wcss.values())

    # Normalise
    x = np.array(ks, dtype=float)
    y = np.array(values, dtype=float)
    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())

    # Distance from each point to the line from (0,1) to (1,0)
    distances = np.abs(x_norm + y_norm - 1) / np.sqrt(2)
    elbow_idx = int(np.argmax(distances))
    return ks[elbow_idx]


def train_kmeans(scaled_data: np.ndarray, k: int) -> KMeans:
    """Train a KMeans model with k clusters. Returns fitted model."""
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(scaled_data)
    return km


def assign_clusters(df: pd.DataFrame, model: KMeans, scaled_data: np.ndarray) -> pd.DataFrame:
    """Add cluster labels to the dataframe."""
    df = df.copy()
    df["Cluster"] = model.labels_
    return df


def compute_silhouette(scaled_data: np.ndarray, labels: np.ndarray) -> float:
    """Return silhouette score for cluster quality (−1 to +1, higher is better)."""
    if len(set(labels)) < 2:
        return 0.0
    return round(float(silhouette_score(scaled_data, labels)), 4)


def get_cluster_profiles(df: pd.DataFrame, original_df: pd.DataFrame, k: int) -> pd.DataFrame:
    """
    Generate a human-readable cluster profile table.
    df            – processed df with 'Cluster' column
    original_df   – raw df (before encoding) to preserve readable labels
    """
    original_df = original_df.copy()
    original_df.columns = original_df.columns.str.strip()
    original_df["Cluster"] = df["Cluster"].values

    numeric_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    profile = original_df.groupby("Cluster")[numeric_cols].mean().round(1)

    # Gender breakdown
    if "Gender" in original_df.columns:
        gender_counts = original_df.groupby("Cluster")["Gender"].value_counts().unstack(fill_value=0)
        profile = pd.concat([profile, gender_counts], axis=1)

    profile["Customer Count"] = original_df.groupby("Cluster").size()
    profile = profile.reset_index()

    # Add segment labels
    profile["Segment Label"] = profile.apply(_label_segment, axis=1)
    return profile


def _label_segment(row) -> str:
    income = row.get("Annual Income (k$)", 50)
    spend  = row.get("Spending Score (1-100)", 50)
    if income >= 70 and spend >= 60:
        return "💎 Premium Spenders"
    elif income >= 70 and spend < 40:
        return "💰 High Income, Low Spend"
    elif income < 45 and spend >= 60:
        return "🛍️ Budget Enthusiasts"
    elif income < 45 and spend < 40:
        return "🔵 Low Income, Low Spend"
    else:
        return "🟡 Moderate Customers"
