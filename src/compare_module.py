"""
compare_module.py  (Group: Student B's models vs Student C's models)

What this file does:
    1. Puts Student B's models (Naive baseline, KNN k=3, KNN k=7) and Student C's
       models (neural networks) in one list.
    2. Tests all of them on the SAME old/new months split with the SAME metrics.
    3. Picks the best real model for each item (lowest MAE, Naive is not counted).
    4. Trains and saves the winner for each item. The price alert (Menu 3)
       uses the winner to predict.

Other files use this like this:
    from src.compare_module import compare_models, best_by_owner, train_and_save_best
"""

from src.model_module import NAIVE, evaluate_models, get_models, train_and_save
from src.nn_module import get_nn_models

BEST_FILE = "models/best_models.pkl"       # saved winners (one model for each item)


def all_models():
    """B's models and C's models together (new, untrained objects every time)."""
    return {**get_models(), **get_nn_models()}


def owner_of(name):
    """Whose model is this? 'Baseline' for Naive, 'B' for KNN, 'C' for neural networks."""
    if name == NAIVE:
        return "Baseline"
    return "B" if name in get_models() else "C"


def compare_models(df, item):
    """
    Test all models of B and C for one item.
    Returns (results, preds, test rows). 'results' has an extra column 'Owner'
    and is sorted with the lowest MAE (best) first.
    """
    results, preds, test_m = evaluate_models(df, item, models=all_models())
    results.insert(1, "Owner", [owner_of(n) for n in results["Model"]])
    return results, preds, test_m


def best_by_owner(results):
    """
    The best model of Student B and the best model of Student C.
    Returns {"B": row, "C": row} (each row is one line of the results table).
    """
    best = {}
    for owner in ("B", "C"):
        part = results[results["Owner"] == owner]
        best[owner] = part.iloc[0]               # results are sorted, so first = best
    return best


def pick_winner(results):
    """The best real model (lowest MAE). Returns (model name, owner)."""
    real = results[results["Owner"] != "Baseline"]
    row = real.iloc[0]
    return row["Model"], row["Owner"]


def train_and_save_best(df, items, path=BEST_FILE):
    """
    For each item: test B's and C's models, pick the winner, train it on all data
    and save it. The saved file works with load_models() and predict_next().
    """
    return train_and_save(df, items, path=path, models=all_models())


# ---------------------------------------------------------------
# Quick test: run this file directly
#     py -m src.compare_module
# ---------------------------------------------------------------
if __name__ == "__main__":
    from src.data_module import load_data, clean_data, ITEMS

    data, _ = clean_data(load_data())
    print(f"{'Item':15s} {'Best B (KNN)':22s} {'Best C (NN)':26s} Winner")
    for name in ITEMS:
        res, _, _ = compare_models(data, name)
        b, c = best_by_owner(res)["B"], best_by_owner(res)["C"]
        win, owner = pick_winner(res)
        print(f"{name:15s} {b['Model']:10s} {b['MAE (PKR)']:8.2f}    "
              f"{c['Model']:22s} {c['MAE (PKR)']:6.2f}   {win} (Student {owner})")
