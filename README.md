# Mehngai Alert: Food Price Predictor and Buying Advisor

AI Lab semester project (instructor: Faiqa Rashid).

**Mehngai Alert** predicts next month's price of everyday food items in five Pakistani cities and gives a simple piece of advice:

| Advice | Meaning |
|---|---|
| **KHARIDO** | Buy now, the price may rise |
| **RUKO** | Wait, the price may fall |
| **THEEK HAI** | No big change expected |

Two students build two different models for the same problem (KNN and a neural network). The system compares them on the same test months and uses the better one for each item. A third part groups food items with K-means by how their prices behave.

## Contents

1. [Quick start](#quick-start)
2. [Team](#team)
3. [How the system works](#how-the-system-works)
4. [Dataset](#dataset)
5. [The app menu](#the-app-menu)
6. [Project structure](#project-structure)
7. [The modules](#the-modules)
8. [Results](#results)
9. [Tests](#tests)
10. [More ways to run the project](#more-ways-to-run-the-project)
11. [Problems and fixes](#problems-and-fixes)
12. [Project requirements checklist](#project-requirements-checklist)
13. [Limits](#limits)
14. [Tools](#tools)

## Quick start

You need **Python 3.10 or newer**. On Windows write `py` instead of `python` if `python` is not found. Open a terminal in the project folder and run:

```powershell
py -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

(On Mac or Linux use `python3 -m venv venv`, `source venv/bin/activate`, and skip the `Set-ExecutionPolicy` line.)

A page opens in the browser at `http://localhost:8501`. The first time you open Menu 3, the models are compared and the winners are trained and saved. This can take up to a minute, and it happens only once.

## Team

| Student | Name | Roll No. | GitHub | Part |
|---|---|---|---|---|
| A | Muhammad Anas Maqbool | 2258045 | [anasawan5454-maker](https://github.com/anasawan5454-maker) | Data: loading, cleaning, charts |
| B | Kausar Hayat | 2258077 | [iamkausarhayat](https://github.com/iamkausarhayat) | KNN prediction, model comparison, app |
| C | Mudassir Ahmed | 2258029 | [mudassirahmed10](https://github.com/mudassirahmed10) | Neural network, K-means, advice |

Repository: <https://github.com/iamkausarhayat/Mehngai-Alert-System>

## How the system works

```
 CSV file ──> Clean data ──> Monthly table ──> Train and test models ──> Pick winner ──> Prediction ──> Advice
 (Anas)        (Anas)         (Kausar)        KNN (Kausar) vs            (compare       (Kausar)       (Mudassir)
                                              Neural network (Mudassir)   module)

                      Clean data ──> K-means groups of food items (Mudassir)
```

**Main idea.** The models do not predict the price in rupees. They predict the **percentage change for next month**, and then turn it back into rupees. Prices have risen for many years, and a model like KNN cannot predict values outside the range it saw in training. The percentage change stays in a similar range every year, so it is a much better target.

**Step by step**

1. **Data (Anas).** Load the CSV, clean it with Pandas and draw four charts for any item.
2. **Features (Kausar).** For each city and month, build one row with the percentage change of the last 3 months, the month number and the city. The target is the change from this month to next month. Months that are missing in the data stay as empty rows, so "1 month ago" always means the real previous month.
3. **Split by time (Kausar).** The older 80% of months are used for training and the newest 20% for testing. We do not shuffle, because a random split would let the model see the future.
4. **Two models, one test.** Kausar's models (KNN with k=3 and k=7) and Mudassir's models (neural network with 16 neurons and with 64+32 neurons) are trained on the same rows and tested on the same months. A **Naive baseline** ("the price stays the same") is also tested. A real model is only useful if it beats the Naive baseline.
5. **Winner.** For each item, the real model with the lowest MAE wins. The winner is trained again on all data and saved in `models/best_models.pkl`.
6. **Prediction and advice.** In Menu 3 the user enters prices. The winner predicts next month's change, and the advice rule turns it into KHARIDO, RUKO or THEEK HAI (more than +2%, less than -2%, or in between).
7. **K-means (Mudassir).** Each item gets three numbers (average monthly change, volatility, seasonality) and K-means puts similar items in the same group.

**Metrics**

| Metric | Meaning | Better is |
|---|---|---|
| MAE | Average mistake in rupees | Smaller |
| RMSE | Like MAE, but big mistakes count more | Smaller |
| R2 | How much of the price movement the model explains | Closer to 1 |

## Dataset

| | |
|---|---|
| Source | WFP Pakistan Food Prices (Humanitarian Data Exchange) |
| File | `data/wfp_food_prices_pak.csv` |
| Size | 14,345 rows, 16 columns |
| Period | January 2004 to September 2026 |
| Cities | Karachi, Lahore, Multan, Peshawar, Quetta |
| Items | 18 in the file. Models are built for 7: Wheat flour, Sugar, Eggs, Milk, Poultry, Oil (cooking), Rice (coarse) |

**Cleaning report:** no missing values, no duplicates and no zero or negative prices were found. There are **35 big one-month jumps** (more than 40%). They are counted and reported, but **kept**, because they are real events such as the fuel price rise in June 2022.

## The app menu

| Menu | What you see | Owner |
|---|---|---|
| 1. Data and charts | Cleaning report and four charts for the chosen item | Anas |
| 2. Model comparison | Table of MAE, RMSE and R2 for all models, the best model of each student, the winner, the two settings of each model and an actual vs predicted chart | Kausar and Mudassir |
| 3. Price alert | Enter this month's and the last 3 months' prices, get next month's price from the winner model, and a coloured advice box | Kausar and Mudassir |
| 4. K-means item groups | Elbow and silhouette charts, a slider for k, a groups table and a scatter chart | Mudassir |

## Project structure

```
Mehngai-Alert-System/
├── app.py                    Streamlit app (menu, loads data and models)
├── mehngai_alert.ipynb       Step-by-step notebook of the whole project
├── requirements.txt          Libraries
├── pytest.ini                Test settings
├── data/
│   └── wfp_food_prices_pak.csv
├── src/                      The modules
│   ├── data_module.py        Anas: load, clean, charts
│   ├── model_module.py       Kausar: features, KNN models, metrics, prediction
│   ├── nn_module.py          Mudassir: neural network models
│   ├── compare_module.py     Group: KNN vs neural network, winner, saving
│   ├── kmeans_module.py      Mudassir: K-means item groups
│   └── advice.py             Mudassir: advice rule
├── ui/                       One file for each menu page
│   ├── page_data.py          Menu 1 (Anas)
│   ├── page_models.py        Menu 2 (Kausar and Mudassir)
│   ├── page_alert.py         Menu 3, prediction part (Kausar)
│   ├── advice_box.py         Menu 3, advice box (Mudassir)
│   └── page_kmeans.py        Menu 4 (Mudassir)
├── tests/                    Tests for every module
├── charts/                   Charts are saved here when you run the project
└── models/                   Saved winner models (created on first run)
```

## The modules

### Anas: Data module (`src/data_module.py`)

- `load_data()` reads the CSV file.
- `clean_data(df)` fixes the types of date and price, counts and removes missing values, duplicates and non-positive prices, counts big jumps, adds year and month columns, and returns the clean table with a report.
- `make_charts(df, item)` saves four charts: average price over time, price in each city, seasonality (average % change in each calendar month) and a boxplot by city for the last 3 years.

### Kausar: Prediction module (`src/model_module.py`)

- `build_monthly` makes one row for each city and month with the features and the target.
- `time_split` splits the months into older (training) and newer (testing).
- `get_models` gives Kausar's models: the Naive baseline, KNN with k=3 and KNN with k=7. KNN needs scaled features, so a `StandardScaler` comes first.
- `evaluate_models` trains and tests models and measures MAE, RMSE and R2. It can also take another set of models, which is how the comparison with Mudassir's models works.
- `train_and_save`, `load_models` and `predict_next` save the best model for each item and use it to predict.

### Mudassir: Neural network, K-means and advice

- `src/nn_module.py`: `get_nn_models` gives two neural networks (`MLPRegressor`), a small one with 16 neurons and a bigger one with 64 and 32 neurons. Features and target are scaled. `evaluate_nn` tests them in the same way as Kausar's models.
- `src/kmeans_module.py`: `item_features` measures average monthly change, volatility and seasonality for each item. `elbow_data` and `plot_elbow` help to choose k. `cluster_items` and `describe_groups` run K-means and describe each group (group 1 is always the calmest).
- `src/advice.py`: `give_advice` turns the predicted % change into KHARIDO, RUKO or THEEK HAI.

### Group: Comparison (`src/compare_module.py`)

- `compare_models` tests the models of Kausar and Mudassir together and adds an `Owner` column.
- `best_by_owner` and `pick_winner` find the best model of each student and the overall winner (lowest MAE, Naive is not counted).
- `train_and_save_best` trains the winner of each item on all data and saves it. Menu 3 uses it.

## Results

Average error (**MAE in rupees**) on the test months (March 2022 to August 2026 for Wheat flour). Lower is better, and the best value in each row is in bold.

| Item | Naive | KNN (k=3) | KNN (k=7) | Neural Network (16) | Neural Network (64,32) | Winner |
|---|---|---|---|---|---|---|
| Wheat flour | 6.50 | 6.82 | **6.37** | 7.64 | 8.59 | KNN (k=7), Kausar |
| Sugar | **4.76** | 4.94 | 4.85 | 4.78 | 6.27 | Neural Network (16), Mudassir |
| Eggs | 24.17 | 23.02 | 22.71 | **19.41** | 23.40 | Neural Network (16), Mudassir |
| Milk | **1.16** | 1.92 | 1.78 | 1.75 | 2.15 | Neural Network (16), Mudassir |
| Poultry | 43.59 | 44.85 | 41.92 | **39.70** | 53.79 | Neural Network (16), Mudassir |
| Oil (cooking) | **6.28** | 9.37 | 8.64 | 9.62 | 10.98 | KNN (k=7), Kausar |
| Rice (coarse) | **3.87** | 5.33 | 4.61 | 4.63 | 5.41 | KNN (k=7), Kausar |

The winner is the best **real** model. The Naive column is only a baseline.

**What the results show**

- Neither model wins everywhere. Kausar's KNN wins 3 items and Mudassir's neural network wins 4 items, so the system picks the better model for each item.
- The real difference is in **Eggs and Poultry**, where prices move a lot. There the neural network is clearly better than KNN and than Naive. For Sugar, Milk and Rice the difference between the two models is very small.
- For slow-moving items (Sugar, Milk, Oil, Rice) the simple Naive guess ("the price stays the same") is as good as or better than the models. We report this as it is.
- **KNN k=7 vs k=3:** k=7 had a lower error for all 7 items, because averaging more neighbours gives a smoother answer.
- **Small vs bigger network:** the small network (16 neurons) had a lower error than the bigger one (64+32) for all 7 items. The bigger network learns the noise of the training data (overfitting).

### K-means (k = 3)

| Group | Items | Behaviour |
|---|---|---|
| 1 | Milk, Ghee, Cooking oil, Sugar, Beans, Lentils (masur, moong), Wage | Calmest prices |
| 2 | Wheat, Wheat flour, Rice (basmati, coarse), Petrol, Diesel | Medium ups and downs |
| 3 | Eggs, Poultry | Big ups and downs and strong seasonality |

The silhouette score is highest at k = 2, but k = 3 is also good (above 0.5) and the elbow chart bends at k = 3. With k = 2 only Eggs and Poultry are separated, so we chose k = 3 to also see the middle group. This agrees with the model results: Eggs and Poultry are the items where prediction helps most.

## Tests

Run all tests with `python -m pytest -v`. There are **63 tests**.

| File | Tests | What it checks |
|---|---|---|
| `tests/test_data_module.py` | 8 | Cleaning report, bad rows removed, types, big jumps kept, charts saved, real dataset size |
| `tests/test_model_module.py` | 19 | Monthly table and target, time split, metrics, Naive baseline, saving, loading, prediction errors |
| `tests/test_nn_module.py` | 6 | Network sizes, learning a simple pattern, same answer every time, same test rows as KNN |
| `tests/test_compare_module.py` | 6 | Owners, best of each student, winner is never Naive, winner is saved and can predict |
| `tests/test_kmeans_module.py` | 12 | Item features, elbow data, groups, same answer every time |
| `tests/test_advice.py` | 12 | Advice for different changes, thresholds, messages |

## More ways to run the project

**The notebook.** Open `mehngai_alert.ipynb` in VS Code or Jupyter, choose the Python that has the libraries installed, and run all cells from top to bottom. Keep the notebook in the project folder.

**One module on its own.** Each prints a short result in the terminal:

```powershell
python -m src.data_module
python -m src.model_module
python -m src.nn_module
python -m src.compare_module
python -m src.kmeans_module
python -m src.advice
```

**One test file.**

```powershell
python -m pytest tests/test_nn_module.py -v
```

## Problems and fixes

| Problem | Fix |
|---|---|
| `python` or `pip` is not found, or `No module named pip` | Use the Windows Python launcher: `py -m venv venv`, then `python -m pip install -r requirements.txt` inside the activated environment. Install Python 3.10+ from python.org and tick "Add python.exe to PATH". |
| `running scripts is disabled` when activating `venv` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first. It only applies to that terminal. |
| `No module named 'src.nn_module'` or similar | Run the commands from the project folder (the one that contains `app.py`), and use `git pull` to get all files. |
| Menu 2 or 3 is slow the first time | The models are being trained. Later runs are fast. |
| `code .` is not recognized | VS Code is not in the PATH. Use `File > Open Folder...` instead. |

## Project requirements checklist

| Requirement from the course brief | Where it is done |
|---|---|
| Real dataset with at least 300 rows, cleaned with Pandas | 14,345 rows, `src/data_module.py` |
| At least 3 Matplotlib charts | 4 charts for every item, plus elbow, silhouette, groups and prediction charts |
| One module for each member | Data (Anas), KNN (Kausar), neural network, K-means and advice (Mudassir) |
| At least one model trained on data | KNN, neural network and K-means |
| Train / test split, at least two metrics | Time-based split, MAE, RMSE and R2 |
| Comparison of two settings or models | KNN k=3 vs k=7, neural network 16 vs 64+32, and KNN vs neural network |
| Simple interface that runs all modules together | Streamlit app with 4 menu pages |
| Clean code, comments and README | Functions with comments, 63 tests, this README |

## Limits

- Prices in Pakistan are also affected by government policy, fuel prices and floods. Our features do not include these.
- The advice is a suggestion, not a guarantee.
- Some months are missing in the data for some items. We do not fill them. Rows that need a missing month are left out of training and testing.
- For stable items the models do not beat the Naive guess. The system still uses the best real model, but the advice for these items should be read with care.
- This is a learning project, not a financial tool.

## Tools

Python, Pandas, Matplotlib, scikit-learn, joblib, Streamlit, Jupyter, pytest, Git and GitHub.