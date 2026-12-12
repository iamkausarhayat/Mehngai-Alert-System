"""
model_module.py  (Student B: Prediction module)

What this file does:
    1. Turns the clean price table into one row per (city, month) with
       "last 3 months" features and a target (next month's price change).
    2. Splits the data by time into train (old months) and test (new months).
    3. Trains and tests Student B's models (Naive baseline, KNN k=3, KNN k=7)
       and measures them with MAE, RMSE and R2.
    4. Saves the best model for each item and predicts next month's price.

Student C's model (neural network) lives in nn_module.py. The two are compared
in compare_module.py, which uses the functions of this file. That is why
evaluate_models() and train_and_save() can also take a dictionary of models.

Main idea:
    We do NOT predict the price in rupees directly. We predict the PERCENTAGE
    CHANGE for next month, and then turn it back into rupees. Prices have gone
    up for many years, and models like KNN cannot predict
    values outside the range they saw in training. Percentage change stays in
    a similar range every year, so it is a much better target.

Other files use this like this:
    from src.model_module import evaluate_models, train_and_save, load_models, predict_next
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
MODEL_FILE = os.path.join("models", "price_models.pkl")
TRAIN_FRACTION = 0.8                                    # old 80% of months = training
FEATURES = ["ret1", "ret2", "ret3", "month_num"]        # numeric features
NAIVE = "Naive (price stays same)"                      # name of the baseline "model"


# ---------------------------------------------------------------
# 1. Build the monthly table (features + target)
# ---------------------------------------------------------------
def build_monthly(df, item):
    """
    Make one row for each (city, month) of one item.

    Columns we create:
        price_now   : average price in this month
        lag1/2/3    : price 1, 2 and 3 months ago
        ret1/2/3    : % change over the last 3 months (these are our features)
        next_price  : price in the next month (the real answer, used to measure error)
        target      : % change from this month to next month (what the model learns)
    """
    d = df[df["commodity"] == item].copy()
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()

    # One column per city, one row per month. asfreq("MS") adds the months that
    # are missing in the data as empty (NaN) rows. This way "1 month ago" always
    # means the real previous month, even if the data has a gap.
    monthly = d.groupby(["market", "month"])["price"].mean().unstack("market")
    monthly = monthly.asfreq("MS")

    parts = []
    for city in monthly.columns:
        s = monthly[city]
        part = pd.DataFrame({"market": city, "month": s.index, "price_now": s.values})
        for k in (1, 2, 3):
            part[f"lag{k}"] = s.shift(k).values       # shift(k) = value k months ago
        part["next_price"] = s.shift(-1).values       # shift(-1) = value next month
        parts.append(part)
    m = pd.concat(parts, ignore_index=True)

    # % changes over the last 3 months
    m["ret1"] = m["price_now"] / m["lag1"] - 1
    m["ret2"] = m["lag1"] / m["lag2"] - 1
    m["ret3"] = m["lag2"] / m["lag3"] - 1
    m["month_num"] = m["month"].dt.month

    # What we want to predict: % change from this month to next month
    m["target"] = m["next_price"] / m["price_now"] - 1
    return m.sort_values(["market", "month"]).reset_index(drop=True)


def make_X(m):
    """Features for the models: 4 numbers + the city turned into 0/1 columns (one-hot)."""
    return pd.get_dummies(m[["market"] + FEATURES], columns=["market"])


# ---------------------------------------------------------------
# 2. Train / test split by time
# ---------------------------------------------------------------
def time_split(m, train_fraction=TRAIN_FRACTION):
    """
    Old months -> train, new months -> test.
    We do not shuffle, because a real user predicts the FUTURE.
    Returns two True/False masks and the cut-off month.
    """
    months = sorted(m["month"].unique())
    cut = months[int(len(months) * train_fraction)]
    return (m["month"] < cut), (m["month"] >= cut), cut


# ---------------------------------------------------------------
# 3. The models we compare
# ---------------------------------------------------------------
def get_models():
    """
    Student B's models. The Naive one has no model (None): it always says
    "next month's price = this month's price". It is only a baseline to beat.
    KNN needs scaled features (StandardScaler), because it works with distances.
    The two KNN settings (k=3 and k=7) are compared with each other.
    """
    return {
        NAIVE: None,
        "KNN (k=3)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3)),
        "KNN (k=7)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7)),
    }


# ---------------------------------------------------------------
# 4. Evaluate: train, predict, measure
# ---------------------------------------------------------------
def evaluate_models(df, item, models=None):
    """
    Train all models on the old months and test them on the new months.
    models : dictionary {name: model}. If it is not given, Student B's models are used.
             (compare_module.py gives B's and C's models together.)
    Returns:
        results : table with MAE, RMSE, R2 for each model (best first)
        preds   : dictionary {model name: predicted prices on the test rows}
        test_m  : the test rows (so we can draw charts)
    """
    m = build_monthly(df, item).dropna()          # keep only complete rows
    X, y = make_X(m), m["target"]
    train, test, cut = time_split(m)
    actual = m.loc[test, "next_price"]            # real prices next month

    rows, preds = [], {}
    for name, model in (models or get_models()).items():
        if model is None:
            change = np.zeros(test.sum())         # naive: 0% change
        else:
            model.fit(X[train], y[train])
            change = model.predict(X[test])       # predicted % change

        # turn the % change back into rupees
        pred = m.loc[test, "price_now"].values * (1 + change)
        preds[name] = pred

        mae = mean_absolute_error(actual, pred)
        rows.append({
            "Model": name,
            "MAE (PKR)": mae,                                          # average mistake
            "RMSE (PKR)": np.sqrt(mean_squared_error(actual, pred)),   # big mistakes count more
            "R2": r2_score(actual, pred),                              # 1 = perfect
            "MAE % of price": 100 * mae / actual.mean(),
        })

    results = pd.DataFrame(rows).round(3).sort_values("MAE (PKR)").reset_index(drop=True)
    return results, preds, m[test]


def plot_predictions(test_m, preds, item, names=None):
    """
    Chart: real price vs predicted price (average of all cities, test months only).
    Returns the matplotlib figure.
    """
    names = names or list(preds.keys())
    t = test_m[["month", "next_price"]].copy()
    for n in names:
        t[n] = preds[n]
    avg = t.groupby("month").mean()                # one value per month

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(avg.index, avg["next_price"], color="black", linewidth=2.5, label="Actual")
    for n in names:
        ax.plot(avg.index, avg[n], linestyle="--", label=n)
    ax.set_title(f"{item}: actual vs predicted price (test months)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Price (PKR)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------
# 5. Save the best model for each item
# ---------------------------------------------------------------
def train_and_save(df, items, path=MODEL_FILE, models=None):
    """
    For each item: find the best real model (lowest MAE, Naive is not counted),
    train it again on ALL data, and save everything in one file.
    models : dictionary {name: model} to choose from (default: Student B's models).
    """
    bundle = {}
    for item in items:
        models_now = models or get_models()
        results, _, _ = evaluate_models(df, item, models_now)
        real = results[results["Model"] != NAIVE]
        best_name = real.iloc[0]["Model"]                # lowest MAE among real models

        m = build_monthly(df, item).dropna()
        X = make_X(m)
        model = models_now[best_name]
        model.fit(X, m["target"])                        # final model sees all data

        bundle[item] = {
            "model": model,
            "model_name": best_name,
            "columns": list(X.columns),                  # needed to build the input later
            "cities": sorted(m["market"].unique()),
            "mae": float(real.iloc[0]["MAE (PKR)"]),
        }

    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load_models(path=MODEL_FILE):
    """Load the saved models. Returns None if the file does not exist yet."""
    return joblib.load(path) if os.path.exists(path) else None


# ---------------------------------------------------------------
# 6. Predict next month for a user
# ---------------------------------------------------------------
def predict_next(bundle, item, city, p_now, p_1, p_2, p_3, month_now):
    """
    p_now = this month's price, p_1/p_2/p_3 = price 1/2/3 months ago,
    month_now = this month's number (1 to 12).
    Returns (predicted price, predicted % change).
    """
    if min(p_now, p_1, p_2, p_3) <= 0:
        raise ValueError("All prices must be greater than zero.")

    info = bundle[item]
    row = {
        "ret1": p_now / p_1 - 1,
        "ret2": p_1 / p_2 - 1,
        "ret3": p_2 / p_3 - 1,
        "month_num": month_now,
    }
    X = pd.DataFrame([row])
    for col in info["columns"]:                     # city columns: 1 for our city, else 0
        if col.startswith("market_"):
            X[col] = 1 if col == f"market_{city}" else 0
    X = X[info["columns"]]                          # same column order as in training

    change = float(info["model"].predict(X)[0])     # predicted % change (as a fraction)
    return p_now * (1 + change), change * 100


# ---------------------------------------------------------------
# Quick test: run this file directly
#     py -m src.model_module
# ---------------------------------------------------------------
if __name__ == "__main__":
    from src.data_module import load_data, clean_data, ITEMS

    data, _ = clean_data(load_data())

    for name in ITEMS:
        res, _, test_part = evaluate_models(data, name)
        print(f"\n=== {name} (test months: {test_part['month'].min():%b %Y} to "
              f"{test_part['month'].max():%b %Y}) ===")
        print(res.to_string(index=False))

    print("\nTraining and saving the best model for each item...")
    models = train_and_save(data, ITEMS)
    for name in ITEMS:
        print(f"  {name}: best model = {models[name]['model_name']}")

    # Example prediction: Eggs in Lahore
    price, pct = predict_next(models, "Eggs", "Lahore", 250, 240, 230, 220, 10)
    print(f"\nExample: Eggs in Lahore -> next month about {price:.1f} PKR ({pct:+.1f}%)")
