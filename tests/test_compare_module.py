"""
tests/test_compare_module.py  (Group: tests for src/compare_module.py)

Run only this file:
    py -m pytest tests/test_compare_module.py -v
"""

import pytest

from src.compare_module import (all_models, best_by_owner, compare_models, owner_of,
                                pick_winner, train_and_save_best)
from src.model_module import NAIVE, load_models, predict_next
from src.nn_module import NN_LARGE, NN_SMALL
from tests.test_model_module import make_prices


def test_all_models_has_b_and_c_models():
    names = set(all_models().keys())
    assert names == {NAIVE, "KNN (k=3)", "KNN (k=7)", NN_SMALL, NN_LARGE}


def test_owner_of():
    assert owner_of(NAIVE) == "Baseline"
    assert owner_of("KNN (k=7)") == "B"
    assert owner_of(NN_SMALL) == "C"


@pytest.fixture(scope="module")
def results():
    res, _, _ = compare_models(make_prices(), "Eggs")
    return res


def test_compare_models_has_owner_column_and_is_sorted(results):
    assert "Owner" in results.columns
    assert len(results) == 5
    assert results["MAE (PKR)"].is_monotonic_increasing


def test_best_by_owner_gives_one_model_each(results):
    best = best_by_owner(results)
    assert owner_of(best["B"]["Model"]) == "B"
    assert owner_of(best["C"]["Model"]) == "C"
    # each one is really the lowest MAE of its owner
    for owner in ("B", "C"):
        part = results[results["Owner"] == owner]
        assert best[owner]["MAE (PKR)"] == part["MAE (PKR)"].min()


def test_winner_is_the_lowest_mae_of_b_and_c_and_never_naive(results):
    name, owner = pick_winner(results)
    assert name != NAIVE and owner in ("B", "C")
    real = results[results["Owner"] != "Baseline"]
    assert results.set_index("Model").loc[name, "MAE (PKR)"] == real["MAE (PKR)"].min()


def test_winner_is_saved_and_can_predict(tmp_path):
    path = str(tmp_path / "best.pkl")
    bundle = train_and_save_best(make_prices(), ["Eggs"], path=path)
    assert bundle["Eggs"]["model_name"] in {"KNN (k=3)", "KNN (k=7)", NN_SMALL, NN_LARGE}
    loaded = load_models(path)
    price, pct = predict_next(loaded, "Eggs", "Lahore", 200, 195, 190, 185, 6)
    assert price == pytest.approx(200 * (1 + pct / 100))
