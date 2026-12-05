# Mehngai Alert: Food Price Predictor and Buying Advisor

AI Lab semester project (instructor: Faiqa Rashid).

Mehngai Alert predicts next month's price of everyday food items in five Pakistani cities and gives a simple piece of advice: **KHARIDO** (buy now), **RUKO** (wait) or **THEEK HAI** (no big change). It also uses K-means to group food items by how their prices behave.

## Team

| Student | Name | Roll No. | GitHub | Module |
|---|---|---|---|---|
| A | Muhammad Anas Maqbool | 2258045 | [anasawan5454maker](https://github.com/anasawan5454maker) | Data module |
| B | Kausar Hayat | 2258077 | [iamkausarhayat](https://github.com/iamkausarhayat) | Prediction module |
| C | Mudassir Ahmed | 2258029 | [mudassirahmed10](https://github.com/mudassirahmed10) | K-means and advice module |

Repository: https://github.com/iamkausarhayat/Mehngai-Alert-System

## What the system does

1. Loads and cleans a real food price dataset and draws charts.
2. Trains five options (Naive, Linear Regression, KNN with k=3, KNN with k=7, Random Forest) and compares them on a time-based test set with MAE, RMSE and R2.
3. Predicts next month's price for a chosen item and city.
4. Turns the prediction into advice (KHARIDO / RUKO / THEEK HAI).
5. Groups food items with K-means by their price behaviour.
6. Runs everything together in one Streamlit app.

**Main idea:** the models do not predict the price in rupees directly. They predict the **percentage change for next month**, and then turn it back into rupees. Prices have risen for many years, and models like KNN and Random Forest cannot predict values outside the range they saw in training. The percentage change stays in a similar range every year.

## Dataset

| | |
|---|---|
| Source | WFP Pakistan Food Prices (Humanitarian Data Exchange) |
| File | `data/wfp_food_prices_pak.csv` |
| Size | 14,345 rows, 16 columns |
| Period | January 2004 to September 2026 |
| Cities | Karachi, Lahore, Multan, Peshawar, Quetta |
| Items | 18 in the file. Models are built for 7: Wheat flour, Sugar, Eggs, Milk, Poultry, Oil (cooking), Rice (coarse) |

Cleaning found no missing values, duplicates or non-positive prices. It found 35 big one-month jumps (more than 40%). These are reported but kept, because they are real events such as the fuel price rise in June 2022.

## Project structure

```text
Mehngai-Alert-System/
├── app.py                    Streamlit app (menu, loads data and models)
├── mehngai_alert.ipynb       Step-by-step notebook
├── requirements.txt          Libraries
├── pytest.ini                Test settings
├── data/
│   └── wfp_food_prices_pak.csv
├── src/                      The modules
│   ├── data_module.py        Student A: load, clean, charts
│   ├── model_module.py       Student B: features, models, metrics, prediction
│   ├── kmeans_module.py      Student C: K-means item groups
│   └── advice.py             Student C: advice rule
├── ui/                       One file for each menu page
│   ├── page_data.py          Menu 1 (Student A)
│   ├── page_models.py        Menu 2 (Student B)
│   ├── page_alert.py         Menu 3, prediction part (Student B)
│   ├── advice_box.py         Menu 3, advice box (Student C)
│   └── page_kmeans.py        Menu 4 (Student C)
├── tests/                    Tests for each module
├── charts/                   Charts are saved here when you run the project
└── models/                   Saved models (created automatically on first run)
```

## How to run

You need Python 3.10 or newer. On Windows you can write `py` instead of `python`.

**1. Install the libraries** (from the project folder):

```text
python -m pip install -r requirements.txt
```

**2. Run the app:**

```text
python -m streamlit run app.py
```

A page opens in the browser. The first time you open Menu 3, the models are trained and saved in `models/price_models.pkl`. This can take a minute.

**3. Run the notebook:** open `mehngai_alert.ipynb` in VS Code or Jupyter, choose the Python that has the libraries installed, and run all cells from top to bottom. Keep the notebook in the project folder.

**4. Run the tests:**

```text
python -m pytest -v
```

**5. Run one module on its own** (each prints a short result in the terminal):

```text
python -m src.data_module
python -m src.model_module
python -m src.kmeans_module
python -m src.advice
```

## The app menu

| Menu | What you see | Owner |
|---|---|---|
| 1. Data and charts | Cleaning report and four charts for the chosen item | Student A |
| 2. Model comparison | Table of MAE, RMSE and R2, KNN k=3 compared with k=7, and an actual vs predicted chart | Student B |
| 3. Price alert | Enter prices, get next month's predicted price and a coloured advice box | Student B and Student C |
| 4. K-means item groups | Elbow and silhouette charts, a k slider, groups table and scatter chart | Student C |

## The modules

### Student A: Data module (`src/data_module.py`)

- `load_data()` reads the CSV file.
- `clean_data(df)` fixes the types of date and price, counts and removes missing values, duplicates and non-positive prices, counts big jumps, adds year and month columns, and returns the clean table with a report.
- `make_charts(df, item)` saves four charts: average price over time, price in each city, seasonality (average % change by calendar month) and a boxplot by city for the last 3 years.

### Student B: Prediction module (`src/model_module.py`)

- `build_monthly` makes one row for each city and month, with the last 3 monthly changes as features and the next month's change as the target. Missing months are kept as empty rows, so "1 month ago" always means the real previous month.
- `time_split` uses the older 80% of months for training and the newest 20% for testing.
- `evaluate_models` trains Naive, Linear Regression, KNN (k=3), KNN (k=7) and Random Forest, and measures MAE, RMSE and R2.
- `train_and_save`, `load_models` and `predict_next` save the best real model for each item and use it to predict.

### Student C: K-means and advice (`src/kmeans_module.py`, `src/advice.py`)

- `item_features` measures three things for each item: average monthly change, volatility and seasonality.
- `elbow_data` and `plot_elbow` help to choose k (elbow method and silhouette score).
- `cluster_items` and `describe_groups` run K-means and describe each group. Group 1 is always the calmest group.
- `give_advice` turns the predicted % change into KHARIDO (more than +2%), RUKO (less than -2%) or THEEK HAI.

## Results

Average error (MAE, in rupees) on the test months. Lower is better.

| Item | Naive | Linear Regression | KNN (k=3) | KNN (k=7) | Random Forest | Beats Naive? |
|---|---|---|---|---|---|---|
| Wheat flour | 6.50 | 6.62 | 6.82 | **6.37** | 6.72 | Yes, by a small margin |
| Sugar | **4.76** | 4.92 | 4.94 | 4.85 | 4.78 | No |
| Eggs | 24.17 | 22.36 | 23.02 | 22.71 | **19.77** | Yes |
| Milk | **1.16** | 2.06 | 1.92 | 1.78 | 1.94 | No |
| Poultry | 43.59 | **41.44** | 44.85 | 41.92 | 46.39 | Yes, by a small margin |
| Oil (cooking) | **6.28** | 8.14 | 9.37 | 8.64 | 9.53 | No |
| Rice (coarse) | **3.87** | 4.33 | 5.33 | 4.61 | 4.20 | No |

- For items whose price changes slowly (Sugar, Milk, Oil, Rice), the simple Naive guess ("the price stays the same") is hard to beat. The models help most for Eggs, where the price moves a lot.
- KNN with k=7 had a lower error than KNN with k=3 for all 7 items, because averaging more neighbours gives a smoother answer.

**K-means (k = 3):**

| Group | Items | Behaviour |
|---|---|---|
| 1 | Milk, Ghee, Cooking oil, Sugar, Beans, Lentils (masur, moong), Wage | Calmest prices |
| 2 | Wheat, Wheat flour, Rice (basmati, coarse), Petrol, Diesel | Medium ups and downs |
| 3 | Eggs, Poultry | Big ups and downs and strong seasonality |

The silhouette score is highest at k = 2, but k = 3 is also good (above 0.5), and the elbow chart bends at k = 3. With k = 2 only Eggs and Poultry are separated, so we chose k = 3 to also see the middle group.

## Limits

- Prices in Pakistan are also affected by government policy, fuel prices and floods. Our features do not include these.
- The advice is a suggestion, not a guarantee.
- Some months are missing in the data for some items. We do not fill them. Rows that need a missing month are left out of training and testing.
- This is a learning project, not a financial tool.

## Tools

Python, Pandas, Matplotlib, scikit-learn, joblib, Streamlit, Jupyter, pytest, Git and GitHub.
