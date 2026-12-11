"""
tests/test_data_module.py  (Student A: tests for src/data_module.py)

Run all tests from the project folder with:
    py -m pytest -v
Run only this file:
    py -m pytest tests/test_data_module.py -v
"""

import os

import matplotlib
matplotlib.use("Agg")          # draw charts without opening windows

import numpy as np
import pandas as pd
import pytest

from src.data_module import (DATA_PATH, ITEMS, _file_name, clean_data, load_data,
                             make_charts)


def messy_table():
    """A small table with every kind of problem: duplicate, missing, bad date, zero, negative."""
    return pd.DataFrame({
        "date":      ["2024-01-15", "2024-02-15", "2024-02-15", "2024-03-15",
                      "not a date", "2024-04-15", "2024-05-15", "2024-06-15"],
        "market":    ["Lahore"] * 8,
        "commodity": ["Eggs"] * 8,
        "unit":      ["Dozen"] * 8,
        "price":     [100, 110, 110, np.nan, 120, 0, -5, 130],
    })


def good_table(months=40):
    """A clean table: 2 cities, one item, prices that slowly go up."""
    dates = pd.date_range("2021-01-15", periods=months, freq="MS") + pd.Timedelta(days=14)
    rows = []
    for city, start in (("Lahore", 100.0), ("Karachi", 110.0)):
        for i, d in enumerate(dates):
            rows.append({"date": d.strftime("%Y-%m-%d"), "market": city, "commodity": "Eggs",
                         "unit": "Dozen", "price": start * (1.01 ** i)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# clean_data
# ---------------------------------------------------------------
def test_report_counts_the_problems():
    _, report = clean_data(messy_table())
    assert report["rows_before"] == 8
    assert report["missing_values"] == 2            # one bad date + one missing price
    assert report["duplicate_rows"] == 1
    assert report["zero_or_negative_prices"] == 2   # the 0 and the -5


def test_bad_rows_are_removed():
    clean, report = clean_data(messy_table())
    assert report["rows_after"] == 3
    assert len(clean) == 3
    assert list(clean["price"]) == [100, 110, 130]  # only the good rows are left, in date order


def test_clean_data_has_correct_types_and_new_columns():
    clean, _ = clean_data(messy_table())
    assert pd.api.types.is_datetime64_any_dtype(clean["date"])
    assert pd.api.types.is_numeric_dtype(clean["price"])
    assert list(clean["year"]) == [2024, 2024, 2024]
    assert list(clean["month_num"]) == [1, 2, 6]


def test_big_jumps_are_counted_but_not_removed():
    table = pd.DataFrame({
        "date": ["2024-01-15", "2024-02-15", "2024-03-15"],
        "market": ["Lahore"] * 3, "commodity": ["Eggs"] * 3, "unit": ["Dozen"] * 3,
        "price": [100, 200, 210],                   # +100% in one month, then +5%
    })
    clean, report = clean_data(table)
    assert report["big_jumps_over_40pct"] == 1
    assert len(clean) == 3                          # nothing was removed


def test_clean_data_does_not_change_the_input_table():
    raw = messy_table()
    clean_data(raw)
    assert len(raw) == 8
    assert not pd.api.types.is_datetime64_any_dtype(raw["date"])   # still text, not changed to dates
    assert raw["date"].iloc[0] == "2024-01-15"


# ---------------------------------------------------------------
# make_charts and helpers
# ---------------------------------------------------------------
def test_make_charts_saves_four_png_files(tmp_path):
    clean, _ = clean_data(good_table())
    paths = make_charts(clean, "Eggs", folder=str(tmp_path))
    assert len(paths) == 4
    for path in paths:
        assert os.path.exists(path)
        assert path.endswith(".png")
        assert os.path.getsize(path) > 1000         # the file is not empty


def test_file_name_is_safe():
    assert _file_name("Oil (cooking)", 1, "trend") == "oil_cooking_1_trend.png"
    assert _file_name("Wheat flour", 3, "seasonality") == "wheat_flour_3_seasonality.png"


# ---------------------------------------------------------------
# Real dataset (skipped if the CSV is not in the data folder)
# ---------------------------------------------------------------
@pytest.mark.skipif(not os.path.exists(DATA_PATH), reason="dataset not found")
def test_real_dataset_is_big_enough_and_has_our_items():
    raw = load_data()
    clean, report = clean_data(raw)
    assert len(clean) >= 300                        # the brief asks for at least 300 rows
    assert report["rows_after"] == len(clean)
    for column in ("date", "market", "commodity", "unit", "price"):
        assert column in clean.columns
    for item in ITEMS:
        assert item in set(clean["commodity"])
