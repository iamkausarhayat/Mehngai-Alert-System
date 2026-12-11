"""
data_module.py  (Student A: Data module)

What this file does:
    1. Loads the food price CSV file.
    2. Cleans the data with Pandas and makes a short cleaning report.
    3. Draws 4 charts for any food item and saves them as PNG files.

Other modules use this file like this:
    from src.data_module import load_data, clean_data, ITEMS
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# Settings (change them here, not inside the functions)
# ---------------------------------------------------------------
DATA_PATH = os.path.join("data", "wfp_food_prices_pak.csv")
CHARTS_DIR = "charts"

# The 7 food items we build models for (names exactly as in the CSV file)
ITEMS = ["Wheat flour", "Sugar", "Eggs", "Milk", "Poultry", "Oil (cooking)", "Rice (coarse)"]

# A price jump bigger than this (40%) in one month is reported as a "big jump"
JUMP_LIMIT = 0.40


# ---------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------
def load_data(path=DATA_PATH):
    """Read the CSV file and return it as a DataFrame."""
    return pd.read_csv(path)


# ---------------------------------------------------------------
# 2. Clean
# ---------------------------------------------------------------
def clean_data(df):
    """
    Clean the raw data.
    Returns two things:
        - the clean DataFrame
        - a dictionary (report) that counts what we found
    """
    report = {"rows_before": len(df)}
    df = df.copy()  # do not change the original table

    # Step 1: make sure date and price have the right type.
    # errors="coerce" turns a bad value into NaT / NaN instead of crashing.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # Step 2: count the problems (before we remove anything)
    report["missing_values"] = int(df[["date", "price"]].isna().sum().sum())
    report["duplicate_rows"] = int(df.duplicated().sum())
    report["zero_or_negative_prices"] = int((df["price"] <= 0).sum())

    # Step 3: remove the problems
    df = df.dropna(subset=["date", "price"])   # rows with missing date or price
    df = df.drop_duplicates()                  # repeated rows
    df = df[df["price"] > 0]                   # prices must be positive

    # Step 4: count big one-month jumps. We only REPORT them.
    # We keep them because they are real events (for example, the fuel
    # price rise in June 2022).
    df = df.sort_values(["commodity", "market", "date"])
    change = df.groupby(["commodity", "market"])["price"].pct_change()
    report["big_jumps_over_40pct"] = int((change.abs() > JUMP_LIMIT).sum())

    # Step 5: add year and month columns (used by charts and models)
    df["year"] = df["date"].dt.year
    df["month_num"] = df["date"].dt.month

    report["rows_after"] = len(df)
    return df.reset_index(drop=True), report


# ---------------------------------------------------------------
# 3. Charts
# ---------------------------------------------------------------
def _file_name(item, number, name):
    """Make a safe file name, e.g. 'Oil (cooking)' -> 'oil_cooking_1_trend.png'."""
    safe = "".join(c if c.isalnum() else "_" for c in item.lower()).strip("_")
    safe = "_".join(part for part in safe.split("_") if part)
    return f"{safe}_{number}_{name}.png"


def make_charts(df, item, folder=CHARTS_DIR):
    """
    Draw 4 charts for one item and save them in the charts folder.
    Returns the list of saved file paths (in order 1 to 4).
    """
    os.makedirs(folder, exist_ok=True)
    d = df[df["commodity"] == item]
    unit = d["unit"].iloc[0]
    paths = []

    # Chart 1: average price of all cities, month by month
    fig, ax = plt.subplots(figsize=(9, 4))
    d.groupby("date")["price"].mean().plot(ax=ax, color="tab:blue")
    ax.set_title(f"{item}: average price over time")
    ax.set_xlabel("Date")
    ax.set_ylabel(f"Price (PKR per {unit})")
    ax.grid(alpha=0.3)
    paths.append(_save(fig, folder, _file_name(item, 1, "trend")))

    # Chart 2: one line for each city
    fig, ax = plt.subplots(figsize=(9, 4))
    by_city = d.groupby(["date", "market"])["price"].mean().unstack("market")
    by_city.plot(ax=ax)
    ax.set_title(f"{item}: price in each city")
    ax.set_xlabel("Date")
    ax.set_ylabel(f"Price (PKR per {unit})")
    ax.legend(title="City")
    ax.grid(alpha=0.3)
    paths.append(_save(fig, folder, _file_name(item, 2, "cities")))

    # Chart 3: seasonality = average % change for each calendar month.
    # We use % change (not price) so that yearly inflation does not hide the pattern.
    d3 = d.sort_values(["market", "date"]).copy()
    d3["pct_change"] = d3.groupby("market")["price"].pct_change() * 100
    season = d3.groupby("month_num")["pct_change"].mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    season.plot(kind="bar", ax=ax, color="tab:green")
    ax.set_title(f"{item}: average % change in each calendar month")
    ax.set_xlabel("Month (1 = January)")
    ax.set_ylabel("Average % change")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)
    paths.append(_save(fig, folder, _file_name(item, 3, "seasonality")))

    # Chart 4: boxplot of prices by city, for the last 3 years only
    recent = d[d["date"] >= d["date"].max() - pd.DateOffset(years=3)]
    cities = sorted(recent["market"].unique())
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.boxplot([recent.loc[recent["market"] == c, "price"] for c in cities])
    ax.set_xticks(range(1, len(cities) + 1))   # box positions start at 1
    ax.set_xticklabels(cities)                 # show the city names
    ax.set_title(f"{item}: price spread by city (last 3 years)")
    ax.set_xlabel("City")
    ax.set_ylabel(f"Price (PKR per {unit})")
    ax.grid(axis="y", alpha=0.3)
    paths.append(_save(fig, folder, _file_name(item, 4, "boxplot")))

    return paths


def _save(fig, folder, file_name):
    """Save one figure as PNG, close it, and return its path."""
    fig.tight_layout()
    path = os.path.join(folder, file_name)
    fig.savefig(path, dpi=110)
    plt.close(fig)  # free memory
    return path


# ---------------------------------------------------------------
# Quick test: run this file directly
#     py -m src.data_module
# ---------------------------------------------------------------
if __name__ == "__main__":
    raw = load_data()
    clean, report = clean_data(raw)

    print("CLEANING REPORT")
    for key, value in report.items():
        print(f"  {key}: {value}")

    print("\nMaking charts...")
    for name in ITEMS:
        files = make_charts(clean, name)
        print(f"  {name}: {len(files)} charts saved")
    print("\nDone. Open the 'charts' folder to see the PNG files.")
