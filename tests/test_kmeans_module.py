"""
tests/test_kmeans_module.py  (Student C: tests for src/kmeans_module.py)

Run all tests from the project folder with:
    py -m pytest -v
Run only this file:
    py -m pytest tests/test_kmeans_module.py -v
"""

import os

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src.data_module import DATA_PATH, clean_data, load_data
from src.kmeans_module import (describe_groups, cluster_items, elbow_data, item_features,
                               plot_elbow, plot_groups)

CALM = ["Calm A", "Calm B", "Calm C"]
WILD = ["Wild A", "Wild B", "Wild C"]


def make_items(months=48):
    """
    Fake clean data: 3 calm items (tiny noise) and 3 wild items (big noise),
    2 cities each, plus 'Short' which has only 10 months of data.
    The same random seed is used, so the data never changes.
    """
    rng = np.random.RandomState(1)
    dates = pd.date_range("2020-01-01", periods=months, freq="MS") + pd.Timedelta(days=14)
    rows = []
    for item, noise in [(n, 0.01) for n in CALM] + [(n, 0.15) for n in WILD]:
        for city in ("Lahore", "Karachi"):
            for i, d in enumerate(dates):
                rows.append({"date": d, "market": city, "commodity": item,
                             "price": 100 * (1.005 ** i) * (1 + noise * rng.randn())})
    for city in ("Lahore", "Karachi"):
        for i, d in enumerate(dates[:10]):
            rows.append({"date": d, "market": city, "commodity": "Short", "price": 100 + i})
    return pd.DataFrame(rows)


def features():
    return item_features(make_items(), min_changes=50)


# ---------------------------------------------------------------
# item_features
# ---------------------------------------------------------------
def test_one_row_per_item_and_three_columns():
    f = features()
    assert list(f.columns) == ["avg_monthly_change_%", "volatility_%", "seasonality_%"]
    assert set(f.index) == set(CALM + WILD)
    assert not f.isna().any().any()


def test_items_with_too_little_data_are_skipped():
    assert "Short" not in features().index


def test_wild_items_have_higher_volatility_than_calm_items():
    f = features()
    assert f.loc[WILD, "volatility_%"].min() > f.loc[CALM, "volatility_%"].max()


# ---------------------------------------------------------------
# elbow_data
# ---------------------------------------------------------------
def test_elbow_data_shapes_and_values():
    ks, inertia, silhouette = elbow_data(features(), k_max=5)
    assert ks == [2, 3, 4, 5]
    assert len(inertia) == len(silhouette) == len(ks)
    assert all(a >= b - 1e-9 for a, b in zip(inertia, inertia[1:]))   # more groups -> tighter groups
    assert all(-1 <= s <= 1 for s in silhouette)


def test_plot_elbow_returns_a_figure():
    ks, inertia, silhouette = elbow_data(features(), k_max=4)
    assert plot_elbow(ks, inertia, silhouette).__class__.__name__ == "Figure"


# ---------------------------------------------------------------
# cluster_items and describe_groups
# ---------------------------------------------------------------
def test_every_item_gets_a_group_and_there_are_k_groups():
    groups = cluster_items(features(), k=2)
    assert len(groups) == 6
    assert set(groups["group"]) == {1, 2}


def test_calm_items_are_together_and_wild_items_are_together():
    groups = cluster_items(features(), k=2)
    assert groups.loc[CALM, "group"].nunique() == 1
    assert groups.loc[WILD, "group"].nunique() == 1
    assert groups.loc[CALM[0], "group"] == 1        # group 1 is the calmest group
    assert groups.loc[WILD[0], "group"] == 2


def test_group_numbers_follow_volatility():
    groups = cluster_items(features(), k=3)
    means = groups.groupby("group")["volatility_%"].mean()
    assert list(means) == sorted(means)             # group 1 lowest, last group highest


def test_clustering_gives_the_same_answer_every_time():
    first = cluster_items(features(), k=3)
    second = cluster_items(features(), k=3)
    assert list(first["group"]) == list(second["group"])


def test_describe_groups_table():
    groups = cluster_items(features(), k=2)
    summary = describe_groups(groups)
    assert len(summary) == 2
    assert summary["items_count"].sum() == 6
    all_names = ", ".join(summary["items"])
    for name in CALM + WILD:
        assert name in all_names


def test_plot_groups_returns_a_figure():
    assert plot_groups(cluster_items(features(), k=2)).__class__.__name__ == "Figure"


# ---------------------------------------------------------------
# Real dataset (skipped if the CSV is not in the data folder)
# ---------------------------------------------------------------
@pytest.mark.skipif(not os.path.exists(DATA_PATH), reason="dataset not found")
def test_real_data_skips_thin_items_and_puts_eggs_with_poultry():
    clean, _ = clean_data(load_data())
    f = item_features(clean)
    assert "Salt" not in f.index
    assert "Lentils (gram)" not in f.index
    assert "Eggs" in f.index

    groups = cluster_items(f, k=3)
    assert groups.loc["Eggs", "group"] == groups.loc["Poultry", "group"]    # same group
    assert groups.loc["Eggs", "group"] == 3                                 # the most volatile group
