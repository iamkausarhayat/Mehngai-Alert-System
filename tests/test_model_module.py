"""
tests/test_model_module.py  (Student B: tests for src/model_module.py)

Run all tests from the project folder with:
    py -m pytest -v
Run only this file:
    py -m pytest tests/test_model_module.py -v
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src.model_module import (FEATURES, NAIVE, build_monthly, evaluate_models,
                              load_models, make_X, plot_predictions, predict_next,
                              time_split, train_and_save)


def make_prices(months=60, gap_month=None):
    """
    Fake clean data for one item ("Eggs") in two cities.
    The price grows about 1% every month with a little noise.
    The same random seed is used, so the data never changes.
    gap_month: if given (0-based), that month is left out of the data.
    """
    rng = np.random.RandomState(0)
    dates = pd.date_range("2019-01-01", periods=months, freq="MS") + pd.Timedelta(days=14)
    rows = []
    for city in ("Lahore", "Karachi"):
        for i, d in enumerate(dates):
            if i == gap_month:
                continue
            rows.append({"date": d, "market": city, "commodity": "Eggs",
                         "price": 100 * (1.01 ** i) * (1 + 0.02 * rng.randn())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# build_monthly
# ---------------------------------------------------------------
def test_build_monthly_has_expected_columns():
    m = build_monthly(make_prices(), "Eggs")
    for col in ["market", "month", "price_now", "lag1", "lag2", "lag3",
                "next_price", "ret1", "ret2", "ret3", "month_num", "target"]:
        assert col in m.columns


def test_build_monthly_target_is_percent_change_to_next_month():
    m = build_monthly(make_prices(), "Eggs").dropna()
    expected = m["next_price"] / m["price_now"] - 1
    assert np.allclose(m["target"], expected)


def test_build_monthly_keeps_missing_month_as_empty_row():
    """A gap in the data must stay a gap, so '1 month ago' is always the real previous month."""
    m = build_monthly(make_prices(months=24, gap_month=10), "Eggs")
    assert len(m[m["market"] == "Lahore"]) == 24           # the gap month is still a row
    assert m[m["market"] == "Lahore"]["price_now"].isna().sum() == 1


def test_build_monthly_ignores_other_items():
    df = make_prices()
    other = df.copy()
    other["commodity"] = "Sugar"
    other["price"] = 5
    m = build_monthly(pd.concat([df, other]), "Eggs")
    assert m["price_now"].dropna().min() > 50               # no Sugar prices (5) inside


# ---------------------------------------------------------------
# make_X
# ---------------------------------------------------------------
def test_make_x_has_features_and_city_columns():
    m = build_monthly(make_prices(), "Eggs").dropna()
    X = make_X(m)
    for col in FEATURES:
        assert col in X.columns
    assert "market_Lahore" in X.columns and "market_Karachi" in X.columns
    assert "market" not in X.columns


# ---------------------------------------------------------------
# time_split
# ---------------------------------------------------------------
def test_time_split_train_is_always_older_than_test():
    m = build_monthly(make_prices(), "Eggs").dropna()
    train, test, cut = time_split(m)
    assert m.loc[train, "month"].max() < m.loc[test, "month"].min()
    assert m.loc[test, "month"].min() == cut


def test_time_split_covers_every_row_without_overlap():
    m = build_monthly(make_prices(), "Eggs").dropna()
    train, test, _ = time_split(m)
    assert (train ^ test).all()                             # each row is in exactly one set


def test_time_split_respects_the_fraction():
    m = build_monthly(make_prices(), "Eggs").dropna()
    train, test, _ = time_split(m, train_fraction=0.8)
    assert 0.7 < train.mean() < 0.9


# ---------------------------------------------------------------
# evaluate_models
# ---------------------------------------------------------------
def test_evaluate_models_returns_all_models_and_metrics():
    results, preds, test_m = evaluate_models(make_prices(), "Eggs")
    assert len(results) == 3                         # Naive, KNN (k=3), KNN (k=7)
    assert NAIVE in set(results["Model"])
    assert "KNN (k=3)" in set(results["Model"]) and "KNN (k=7)" in set(results["Model"])
    for col in ["MAE (PKR)", "RMSE (PKR)", "R2"]:
        assert col in results.columns
    assert set(preds.keys()) == set(results["Model"])
    assert all(len(p) == len(test_m) for p in preds.values())


def test_evaluate_models_can_take_another_set_of_models():
    """compare_module gives B's and C's models together through the 'models' input."""
    from sklearn.linear_model import LinearRegression
    results, preds, _ = evaluate_models(make_prices(), "Eggs", models={"Linear": LinearRegression()})
    assert list(results["Model"]) == ["Linear"]
    assert list(preds.keys()) == ["Linear"]


def test_evaluate_models_is_sorted_best_first_and_errors_are_not_negative():
    results, _, _ = evaluate_models(make_prices(), "Eggs")
    assert results["MAE (PKR)"].is_monotonic_increasing
    assert (results["MAE (PKR)"] >= 0).all()
    assert (results["RMSE (PKR)"] >= results["MAE (PKR)"] - 1e-6).all()   # RMSE is never below MAE


def test_naive_predicts_that_the_price_stays_the_same():
    _, preds, test_m = evaluate_models(make_prices(), "Eggs")
    assert np.allclose(preds[NAIVE], test_m["price_now"].values)


# ---------------------------------------------------------------
# train_and_save, load_models, predict_next
# ---------------------------------------------------------------
@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("models") / "m.pkl")
    return train_and_save(make_prices(), ["Eggs"], path=path), path


def test_train_and_save_never_picks_naive(bundle):
    b, _ = bundle
    assert b["Eggs"]["model_name"] != NAIVE
    assert b["Eggs"]["mae"] >= 0


def test_load_models_returns_none_if_file_missing(tmp_path):
    assert load_models(str(tmp_path / "missing.pkl")) is None


def test_saved_models_can_be_loaded(bundle):
    _, path = bundle
    loaded = load_models(path)
    assert "Eggs" in loaded
    assert loaded["Eggs"]["cities"] == ["Karachi", "Lahore"]


def test_predict_next_returns_price_and_matching_percent(bundle):
    b, _ = bundle
    price, pct = predict_next(b, "Eggs", "Lahore", 200, 195, 190, 185, 6)
    assert price > 0
    assert price == pytest.approx(200 * (1 + pct / 100))


@pytest.mark.parametrize("bad", [0, -5])
def test_predict_next_rejects_prices_that_are_zero_or_negative(bundle, bad):
    b, _ = bundle
    with pytest.raises(ValueError):
        predict_next(b, "Eggs", "Lahore", 200, bad, 190, 185, 6)


# ---------------------------------------------------------------
# plot_predictions
# ---------------------------------------------------------------
def test_plot_predictions_returns_a_figure():
    import matplotlib.pyplot as plt
    _, preds, test_m = evaluate_models(make_prices(), "Eggs")
    fig = plot_predictions(test_m, preds, "Eggs")
    assert fig is not None
    plt.close(fig)
