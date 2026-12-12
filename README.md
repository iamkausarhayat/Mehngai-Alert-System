# Mehngai Alert: Food Price Predictor and Buying Advisor

AI Lab semester project (instructor: Faiqa Rashid).

Mehngai Alert predicts next month's price of everyday food items in five Pakistani cities and gives a simple piece of advice: **KHARIDO** (buy now), **RUKO** (wait) or **THEEK HAI** (no big change). Student B (KNN) and Student C (neural network) each train their own model, the two are compared, and the better one is used for the advice. It also uses K-means to group food items by how their prices behave.

## Team

| Student | Name | Roll No. | GitHub | Module |
|---|---|---|---|---|
| A | Muhammad Anas Maqbool | 2258045 | [anasawan5454maker](https://github.com/anasawan5454maker) | Data module |
| B | Kausar Hayat | 2258077 | [iamkausarhayat](https://github.com/iamkausarhayat) | Prediction module (KNN) |
| C | Mudassir Ahmed | 2258029 | [mudassirahmed10](https://github.com/mudassirahmed10) | Neural network model, K-means and advice module |

Repository: https://github.com/iamkausarhayat/Mehngai-Alert-System

## What the system does

1. Loads and cleans a real food price dataset and draws charts.
2. Student B trains KNN (k=3 and k=7) and Student C trains a neural network (16 neurons and 64+32 neurons). Both are compared with a Naive baseline on the same time-based test set with MAE, RMSE and R2.
3. Picks the winner (lowest MAE) for each item and uses it to predict next month's price for a chosen item and city.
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
│   ├── model_module.py       Student B: features, KNN models, metrics, prediction
│   ├── nn_module.py          Student C: neural network models
│   ├── compare_module.py     Group: B vs C comparison, winner, saving
│   ├── kmeans_module.py      Student C: K-means item groups
│   └── advice.py             Student C: advice rule
├── ui/                       One file for each menu page
│   ├── page_data.py          Menu 1 (Student A)
│   ├── page_models.py        Menu 2 (Student B vs Student C)
│   ├── page_alert.py         Menu 3, prediction part (Student B)
│   ├── advice_box.py         Menu 3, advice box (Student C)
│   └── page_kmeans.py        Menu 4 (Student C)
├── tests/                    Tests for each module
├── charts/                   Charts are saved here when you run the project
└── models/                   Saved winner models (created automatically on first run)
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

A page opens in the browser. The first time you open Menu 3, the models of B and C are compared, the winner of each item is trained and saved in `models/best_models.pkl`. This can take a minute.

**3. Run the notebook:** open `mehngai_alert.ipynb` in VS Code or Jupyter, choose the Python that has the libraries installed, and run all cells from top to bottom. Keep the notebook in the project folder.

**4. Run the tests:**

```text
python -m pytest -v
```

**5. Run one module on its own** (each prints a short result in the terminal):

```text
python -m src.data_module
python -m src.model_module
python -m src.nn_module
python -m src.compare_module
python -m src.kmeans_module
python -m src.advice
```

## The app menu

| Menu | What you see | Owner |
|---|---|---|
| 1. Data and charts | Cleaning report and four charts for the chosen item | Student A |
| 2. Model comparison | Table of MAE, RMSE and R2 for B's and C's models, the best model of each student, the winner, two settings of each model and an actual vs predicted chart | Student B and Student C |
| 3. Price alert | Enter prices, get next month's price from the winner model and a coloured advice box | Student B and Student C |
| 4. K-means item groups | Elbow and silhouette charts, a k slider, groups table and scatter chart | Student C |

## The modules

### Student A: Data module (`src/data_module.py`)

- `load_data()` reads the CSV file.
- `clean_data(df)` fixes the types of date and price, counts and removes missing values, duplicates and non-positive prices, counts big jumps, adds year and month columns, and returns the clean table with a report.
- `make_charts(df, item)` saves four charts: average price over time, price in each city, seasonality (average % change by calendar month) and a boxplot by city for the last 3 years.

### Student B: Prediction module (`src/model_module.py`)

- `build_monthly` makes one row for each city and month, with the last 3 monthly changes as features and the next month's change as the target. Missing months are kept as empty rows, so "1 month ago" always means the real previous month.
- `time_split` uses the older 80% of months for training and the newest 20% for testing.
- `get_models` gives Student B's models: the Naive baseline, KNN with k=3 and KNN with k=7.
- `evaluate_models` trains and tests models and measures MAE, RMSE and R2. It can also take another set of models (used for the comparison with Student C).
- `train_and_save`, `load_models` and `predict_next` save the best model for each item and use it to predict.

### Student C: Neural network, K-means and advice (`src/nn_module.py`, `src/kmeans_module.py`, `src/advice.py`)

- `get_nn_models` gives two neural networks (`MLPRegressor`): a small one with 16 neurons and a bigger one with 64 and 32 neurons. Features and target are scaled.
- `evaluate_nn` tests them in the same way as Student B's models (same features, same split, same metrics).

- `item_features` measures three things for each item: average monthly change, volatility and seasonality.
- `elbow_data` and `plot_elbow` help to choose k (elbow method and silhouette score).
- `cluster_items` and `describe_groups` run K-means and describe each group. Group 1 is always the calmest group.
- `give_advice` turns the predicted % change into KHARIDO (more than +2%), RUKO (less than -2%) or THEEK HAI.

### Group: comparison (`src/compare_module.py`)

- `compare_models` tests the models of B and C together and adds an `Owner` column.
- `best_by_owner` and `pick_winner` find the best model of each student and the overall winner (lowest MAE, Naive is not counted).
- `train_and_save_best` trains the winner of each item on all data and saves it. Menu 3 uses it.

## Results

Average error (MAE, in rupees) on the test months. Lower is better.

| Item | Naive | KNN (k=3) | KNN (k=7) | Neural Network (16) | Neural Network (64,32) | Winner |
|---|---|---|---|---|---|---|
| Wheat flour | 6.50 | 6.82 | **6.37** | 7.64 | 8.59 | KNN (k=7), Student B |
| Sugar | **4.76** | 4.94 | 4.85 | 4.78 | 6.27 | Neural Network (16), Student C |
| Eggs | 24.17 | 23.02 | 22.71 | **19.41** | 23.40 | Neural Network (16), Student C |
| Milk | **1.16** | 1.92 | 1.78 | 1.75 | 2.15 | Neural Network (16), Student C |
| Poultry | 43.59 | 44.85 | 41.92 | **39.70** | 53.79 | Neural Network (16), Student C |
| Oil (cooking) | **6.28** | 9.37 | 8.64 | 9.62 | 10.98 | KNN (k=7), Student B |
| Rice (coarse) | **3.87** | 5.33 | 4.61 | 4.63 | 5.41 | KNN (k=7), Student B |

- The winner is the best real model (Naive is only a baseline). Student B's KNN wins 3 items and Student C's neural network wins 4 items.
- For items whose price changes slowly (Sugar, Milk, Oil, Rice), the simple Naive guess ("the price stays the same") is hard to beat. The real models help most for Eggs and Poultry, where the price moves a lot.
- KNN with k=7 had a lower error than KNN with k=3 for all 7 items, because averaging more neighbours gives a smoother answer.
- The small neural network (16 neurons) had a lower error than the bigger one (64 and 32 neurons) for all 7 items. The bigger network learns the noise of the training data (overfitting).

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
