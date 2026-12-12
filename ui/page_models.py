"""
ui/page_models.py  (Menu 2 - Model comparison: Student B vs Student C)

Shows the table of MAE / RMSE / R2 for the models of Student B (KNN) and
Student C (neural network), the best model of each student, the winner,
and an actual vs predicted chart.
"""

import matplotlib.pyplot as plt
import streamlit as st

from src.compare_module import best_by_owner, compare_models, pick_winner
from src.model_module import NAIVE, plot_predictions


@st.cache_data
def _compare(_df, item):
    """Train and test all models for one item (cached, so it only runs once per item)."""
    return compare_models(_df, item)


def show_models_page(df, items):
    st.header("2. Model comparison: Student B vs Student C")
    st.write(
        "Student B uses **KNN** and Student C uses a **neural network**. Every model is "
        "trained on the older months and tested on the newest months. The model with "
        "the lowest error (MAE) is the winner and is used for the price alert. "
        "A real model is only useful if it beats the Naive baseline "
        "('the price stays the same')."
    )

    item = st.selectbox("Choose an item", items, key="models_item")
    with st.spinner("Training and testing models..."):
        results, preds, test_m = _compare(df, item)

    first, last = test_m["month"].min(), test_m["month"].max()
    st.caption(f"Test months: {first:%b %Y} to {last:%b %Y}. Lower MAE and RMSE are better. "
               f"R2 closer to 1 is better.")
    st.dataframe(results)

    # --- Winner ---------------------------------------------------------
    best = best_by_owner(results)
    col1, col2 = st.columns(2)
    col1.metric("Student B: best KNN (MAE)", f"{best['B']['MAE (PKR)']:.2f} PKR",
                help=best["B"]["Model"])
    col2.metric("Student C: best neural network (MAE)", f"{best['C']['MAE (PKR)']:.2f} PKR",
                help=best["C"]["Model"])

    winner, owner = pick_winner(results)
    naive_mae = results.set_index("Model").loc[NAIVE, "MAE (PKR)"]
    win_mae = results.set_index("Model").loc[winner, "MAE (PKR)"]
    if win_mae < naive_mae:
        st.success(f"Winner: {winner} (Student {owner}), MAE {win_mae:.2f}. "
                   f"It beats the Naive baseline (MAE {naive_mae:.2f}) and is used for the price alert.")
    else:
        st.warning(f"Winner: {winner} (Student {owner}), MAE {win_mae:.2f}. "
                   f"It does NOT beat the Naive baseline (MAE {naive_mae:.2f}) for this item. "
                   f"It is still used for the price alert, but treat the advice carefully.")

    # --- Two settings of each model ------------------------------------
    st.subheader("Two settings of each model")
    mae = results.set_index("Model")["MAE (PKR)"]
    a, b, c, d = st.columns(4)
    a.metric("KNN (k=3) MAE", f"{mae['KNN (k=3)']:.2f}")
    b.metric("KNN (k=7) MAE", f"{mae['KNN (k=7)']:.2f}")
    c.metric("Neural Network (16) MAE", f"{mae['Neural Network (16)']:.2f}")
    d.metric("Neural Network (64,32) MAE", f"{mae['Neural Network (64,32)']:.2f}")

    # --- Chart ----------------------------------------------------------
    st.subheader("Actual vs predicted price")
    chosen = st.multiselect("Models to show", list(preds.keys()),
                            default=[NAIVE, best["B"]["Model"], best["C"]["Model"]],
                            key="models_show")
    if chosen:
        fig = plot_predictions(test_m, preds, item, chosen)
        st.pyplot(fig)
        plt.close(fig)
