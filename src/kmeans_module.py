"""
kmeans_module.py  (Student C: K-means part)

What this file does:
    1. For every food item, measures how its price behaves (3 numbers).
    2. Uses the elbow method and silhouette score to help choose k.
    3. Groups the items with K-means (items with similar behaviour go together).
    4. Describes each group in a small table and draws charts.

The 3 numbers (features) for each item:
    avg_monthly_change_% : on average, how fast the price goes up each month
    volatility_%         : how much the monthly change jumps around (standard deviation)
    seasonality_%        : difference between the best and worst calendar month

Other files use this like this:
    from src.kmeans_module import item_features, elbow_data, cluster_items, describe_groups
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
MIN_CHANGES = 300      # items with fewer price changes than this are skipped (too little data)
DEFAULT_K = 3          # number of groups we use by default
RANDOM_STATE = 42      # makes K-means give the same answer every time


# ---------------------------------------------------------------
# 1. Features: one row per item
# ---------------------------------------------------------------
def item_features(df, min_changes=MIN_CHANGES):
    """
    Build a table with one row per item and 3 behaviour columns.
    Items with too little data (Lentils (gram) and Salt) are skipped.
    """
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()

    rows = {}
    for item, g in df.groupby("commodity"):
        # monthly average price: one column per city, one row per month
        monthly = g.groupby(["market", "month"])["price"].mean().unstack("market")
        monthly = monthly.asfreq("MS")      # missing months become empty rows

        # % change from the previous month, for every city
        change = monthly.pct_change(fill_method=None) * 100
        long = change.stack().rename("change").reset_index()   # columns: month, market, change
        long["month_num"] = long["month"].dt.month

        if len(long) < min_changes:
            continue                         # skip items with too little data

        by_month = long.groupby("month_num")["change"].mean()  # average change per calendar month
        rows[item] = {
            "avg_monthly_change_%": long["change"].mean(),
            "volatility_%": long["change"].std(),
            "seasonality_%": by_month.max() - by_month.min(),
        }
    return pd.DataFrame(rows).T.round(3)


# ---------------------------------------------------------------
# 2. Help to choose k: elbow method + silhouette score
# ---------------------------------------------------------------
def elbow_data(feat, k_max=7):
    """
    Try k = 2, 3, ... k_max. For each k we save:
        inertia    : how spread out the groups are (smaller = tighter groups)
        silhouette : how well separated the groups are (closer to 1 = better)
    """
    X = StandardScaler().fit_transform(feat)       # put all 3 features on the same scale
    ks = list(range(2, min(k_max, len(feat) - 1) + 1))
    inertia, silhouette = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        inertia.append(km.inertia_)
        silhouette.append(silhouette_score(X, km.labels_))
    return ks, inertia, silhouette


def plot_elbow(ks, inertia, silhouette):
    """Two small charts side by side: elbow (inertia) and silhouette score."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax1.plot(ks, inertia, marker="o", color="tab:blue")
    ax1.set_title("Elbow method")
    ax1.set_xlabel("k (number of groups)")
    ax1.set_ylabel("Inertia (smaller = tighter groups)")
    ax1.grid(alpha=0.3)

    ax2.plot(ks, silhouette, marker="o", color="tab:orange")
    ax2.set_title("Silhouette score")
    ax2.set_xlabel("k (number of groups)")
    ax2.set_ylabel("Score (closer to 1 = better)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------
# 3. Make the groups
# ---------------------------------------------------------------
def cluster_items(feat, k=DEFAULT_K):
    """
    Run K-means and add a 'group' column to the table.
    Group 1 is always the calmest group (lowest volatility),
    and the last group is the most volatile one.
    """
    X = StandardScaler().fit_transform(feat)
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)

    out = feat.copy()
    out["group"] = km.labels_

    # K-means gives random label numbers (0, 1, 2). We rename them
    # 1, 2, 3 in order of volatility, so the numbers have a meaning.
    order = out.groupby("group")["volatility_%"].mean().sort_values().index
    rename = {old: new for new, old in enumerate(order, start=1)}
    out["group"] = out["group"].map(rename)
    return out.sort_values(["group", "volatility_%"])


def describe_groups(clustered):
    """One row per group: how many items, average of each feature, and the item names."""
    features = clustered.drop(columns="group")
    summary = features.groupby(clustered["group"]).mean().round(2)
    summary.insert(0, "items_count", clustered.groupby("group").size())
    summary["items"] = [", ".join(clustered[clustered["group"] == g].index)
                        for g in summary.index]
    return summary


def plot_groups(clustered):
    """Scatter chart: volatility (x) vs average monthly change (y), coloured by group."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for g, part in clustered.groupby("group"):
        ax.scatter(part["volatility_%"], part["avg_monthly_change_%"], s=70, label=f"Group {g}")
        for name, row in part.iterrows():
            ax.annotate(name, (row["volatility_%"], row["avg_monthly_change_%"]),
                        fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_title("Food items grouped by price behaviour")
    ax.set_xlabel("Volatility % (how much the monthly change jumps)")
    ax.set_ylabel("Average monthly change %")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------
# Quick test: run this file directly
#     py -m src.kmeans_module
# ---------------------------------------------------------------
if __name__ == "__main__":
    from src.data_module import load_data, clean_data

    data, _ = clean_data(load_data())
    feat = item_features(data)

    print("ITEM FEATURES")
    print(feat.to_string())

    ks, inertia, sil = elbow_data(feat)
    print("\nELBOW AND SILHOUETTE")
    for k, i, s in zip(ks, inertia, sil):
        print(f"  k={k}: inertia={i:.2f}, silhouette={s:.3f}")

    groups = cluster_items(feat, k=DEFAULT_K)
    print(f"\nGROUPS (k={DEFAULT_K})")
    summary = describe_groups(groups)
    for g, row in summary.iterrows():
        print(f"  Group {g} ({row['items_count']} items): "
              f"change={row['avg_monthly_change_%']}%, volatility={row['volatility_%']}%, "
              f"seasonality={row['seasonality_%']}%")
        print(f"      {row['items']}")
