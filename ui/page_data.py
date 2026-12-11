"""
ui/page_data.py  (Student A: Menu 1 - Data and charts)

Shows the cleaning report and the 4 charts for the item the user picks.
"""

import pandas as pd
import streamlit as st

from src.data_module import make_charts


def show_data_page(df, report, items):
    st.header("1. Data and charts")
    st.write(
        "This page shows what we found when we cleaned the data, "
        "and four charts for any food item."
    )

    # --- Cleaning report -------------------------------------------------
    st.subheader("Cleaning report")
    table = pd.DataFrame({"Check": list(report.keys()), "Value": list(report.values())})
    st.table(table)
    st.caption(
        "Big jumps (more than 40% in one month) are only counted, not removed, "
        "because they are real events such as fuel price rises."
    )

    # --- Charts ----------------------------------------------------------
    st.subheader("Charts")
    item = st.selectbox("Choose an item", items, key="data_item")
    paths = make_charts(df, item)          # draws and saves the 4 charts

    left, right = st.columns(2)
    with left:
        st.image(paths[0])
        st.image(paths[2])
    with right:
        st.image(paths[1])
        st.image(paths[3])
