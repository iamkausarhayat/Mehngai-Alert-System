"""
app.py - Mehngai Alert (Streamlit interface)

Run it with:
    streamlit run app.py        (or:  py -m streamlit run app.py)

This file only builds the menu and loads the data and models once.
Each menu page lives in its own file inside the 'ui' folder:
    ui/page_data.py     -> Menu 1 (Student A)
    ui/page_models.py   -> Menu 2 (Student B vs Student C)
    ui/page_alert.py    -> Menu 3 (Student B) + ui/advice_box.py (Student C)
    ui/page_kmeans.py   -> Menu 4 (Student C)
"""

import os
import streamlit as st

from src.data_module import load_data, clean_data, ITEMS
from src.compare_module import BEST_FILE, train_and_save_best
from src.model_module import load_models
from ui.page_data import show_data_page
from ui.page_models import show_models_page
from ui.page_alert import show_alert_page
from ui.page_kmeans import show_kmeans_page

st.set_page_config(page_title="Mehngai Alert", page_icon="🛒", layout="wide")


@st.cache_data
def get_data():
    """Load and clean the data once."""
    return clean_data(load_data())


@st.cache_resource
def get_bundle(_df):
    """Load the saved winner models. If the file is missing, compare B and C, then train and save them."""
    bundle = load_models(BEST_FILE)
    if bundle is None:
        bundle = train_and_save_best(_df, ITEMS, BEST_FILE)
    return bundle


# ---- Load data ----------------------------------------------------------
if not os.path.exists(os.path.join("data", "wfp_food_prices_pak.csv")):
    st.error("Dataset not found. Put wfp_food_prices_pak.csv inside the 'data' folder "
             "and run the app from the project folder.")
    st.stop()

df, report = get_data()

# ---- Sidebar menu -------------------------------------------------------
st.sidebar.title("🛒 Mehngai Alert")
st.sidebar.caption("Food price predictor and buying advisor")
MENU = ["1. Data and charts", "2. Model comparison", "3. Price alert", "4. K-means item groups"]
choice = st.sidebar.radio("Menu", MENU)
st.sidebar.caption(f"Data: {len(df):,} rows, {df['date'].min():%b %Y} to {df['date'].max():%b %Y}")

# ---- Show the chosen page ----------------------------------------------
if choice == MENU[0]:
    show_data_page(df, report, ITEMS)
elif choice == MENU[1]:
    show_models_page(df, ITEMS)
elif choice == MENU[2]:
    with st.spinner("Loading models (the first time can take a minute)..."):
        bundle = get_bundle(df)
    show_alert_page(df, bundle, ITEMS)
else:
    show_kmeans_page(df)
