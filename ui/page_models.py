"""
ui/page_models.py  (Student B: Menu 2 - Model comparison)

Shows the table of MAE / RMSE / R2 for all models and an actual vs predicted chart.
"""

import matplotlib.pyplot as plt
import streamlit as st

from src.model_module import NAIVE, evaluate_models, plot_predictions


@st.cache_data
def _evaluate(_df, item):
    """Train and test all models for one item (cached, so it only runs once per item)."""
    return evaluate_models(_df, item)


def show_models_page(df, items):
    st.header("2. Model comparison")
    st.write(
        "We train five options on the older months and test them on the newest "
        "months. A real model is only useful if it beats the Naive baseline "
        "('the price stays the same')."
    )

    item = st.selectbox("Choose an item", items, key="models_item")
    with st.spinner("Training and testing models..."):
        results, preds, test_m = _evaluate(df, item)

    first, last = test_m["month"].min(), test_m["month"].max()
    st.caption(f"Test months: {first:%b %Y} to {last:%b %Y}. Lower MAE and RMSE are better. "
               f"R2 closer to 1 is better.")
    st.dataframe(results)

    # --- Two settings of KNN: k = 3 vs k = 7 ----------------------------
    st.subheader("KNN: k = 3 compared with k = 7")
    mae = results.set_index("Model")["MAE (PKR)"]
    col1, col2 = st.columns(2)
    col1.metric("KNN (k=3) MAE", f"{mae['KNN (k=3)']:.2f} PKR")
    col2.metric("KNN (k=7) MAE", f"{mae['KNN (k=7)']:.2f} PKR")

    # --- Is the best real model better than Naive? ----------------------
    real = results[results["Model"] != NAIVE].iloc[0]
    naive_mae = mae[NAIVE]
    if real["MAE (PKR)"] < naive_mae:
        st.success(f"Best real model: {real['Model']} (MAE {real['MAE (PKR)']:.2f}). "
                   f"It beats the Naive baseline (MAE {naive_mae:.2f}).")
    else:
        st.warning(f"Best real model: {real['Model']} (MAE {real['MAE (PKR)']:.2f}). "
                   f"It does NOT beat the Naive baseline (MAE {naive_mae:.2f}) for this item.")

    # --- Chart ----------------------------------------------------------
    st.subheader("Actual vs predicted price")
    chosen = st.multiselect("Models to show", list(preds.keys()),
                            default=[NAIVE, "KNN (k=7)", "Random Forest"], key="models_show")
    if chosen:
        fig = plot_predictions(test_m, preds, item, chosen)
        st.pyplot(fig)
        plt.close(fig)
