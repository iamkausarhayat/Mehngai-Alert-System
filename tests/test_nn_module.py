"""
tests/test_nn_module.py  (Student C: tests for src/nn_module.py)

Run all tests from the project folder with:
    py -m pytest -v
Run only this file:
    py -m pytest tests/test_nn_module.py -v
"""

import numpy as np
import pandas as pd
import pytest

from src.nn_module import NN_LARGE, NN_SMALL, evaluate_nn, get_nn_models, make_network
from tests.test_model_module import make_prices


def test_two_settings_exist():
    models = get_nn_models()
    assert list(models.keys()) == [NN_SMALL, NN_LARGE]


def test_networks_have_the_right_size():
    """The small network has 1 hidden layer (16), the large one has 2 (64 and 32)."""
    small = make_network((16,)).steps[-1][1].regressor
    large = make_network((64, 32)).steps[-1][1].regressor
    assert small.hidden_layer_sizes == (16,)
    assert large.hidden_layer_sizes == (64, 32)


def test_a_network_can_learn_a_simple_pattern():
    """y = 2 * x1 should be learned well, so the error on new rows must be small."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"x1": rng.uniform(-1, 1, 300), "x2": rng.uniform(-1, 1, 300)})
    y = 0.01 * 2 * X["x1"]                      # small numbers, like a % change
    model = make_network((16,)).fit(X[:250], y[:250])
    error = np.abs(model.predict(X[250:]) - y[250:]).mean()
    assert error < 0.005


def test_same_seed_gives_same_answer():
    df = make_prices()
    r1, _, _ = evaluate_nn(df, "Eggs")
    r2, _, _ = evaluate_nn(df, "Eggs")
    assert r1.equals(r2)


def test_evaluate_nn_returns_both_networks_with_all_metrics():
    results, preds, test_m = evaluate_nn(make_prices(), "Eggs")
    assert set(results["Model"]) == {NN_SMALL, NN_LARGE}
    for col in ["MAE (PKR)", "RMSE (PKR)", "R2"]:
        assert col in results.columns
    assert (results["MAE (PKR)"] >= 0).all()
    assert all(len(p) == len(test_m) for p in preds.values())
    assert all(np.isfinite(p).all() for p in preds.values())    # no NaN or infinity


def test_networks_use_the_same_test_rows_as_student_b():
    """Fair comparison: B and C must be tested on exactly the same rows."""
    from src.model_module import evaluate_models
    df = make_prices()
    _, _, test_b = evaluate_models(df, "Eggs")
    _, _, test_c = evaluate_nn(df, "Eggs")
    assert test_b[["market", "month"]].equals(test_c[["market", "month"]])
