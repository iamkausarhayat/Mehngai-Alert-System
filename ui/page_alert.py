"""
ui/page_alert.py  (Student B: Menu 3 - Price alert)

The user enters this month's price and the 3 earlier prices.
We predict next month's price (model_module) and show advice (advice_box).
"""

import streamlit as st

from src.compare_module import owner_of
from src.model_module import build_monthly, predict_next
from ui.advice_box import show_advice


def _latest_prices(df, item, city):
    """Latest real prices for this city, used to fill the boxes with sensible values."""
    m = build_monthly(df, item)
    rows = m[(m["market"] == city) & m["price_now"].notna()]
    last = rows.iloc[-1]
    now = float(last["price_now"])
    # if an earlier month is missing in the data, use this month's price instead
    prices = [now] + [float(last[f"lag{k}"]) if last[f"lag{k}"] == last[f"lag{k}"] else now
                      for k in (1, 2, 3)]
    return prices, int(last["month"].month), last["month"]


def show_alert_page(df, bundle, items):
    st.header("3. Price alert")
    st.write("Enter the prices and we will predict next month's price and give advice.")

    col1, col2 = st.columns(2)
    item = col1.selectbox("Item", items, key="alert_item")
    city = col2.selectbox("City", bundle[item]["cities"], key="alert_city")

    defaults, month_default, last_month = _latest_prices(df, item, city)
    st.caption(f"The boxes are filled with the latest real prices in the data ({last_month:%b %Y}). "
               f"You can change them.")

    key = f"{item}_{city}"                      # new item/city -> boxes get new default values
    a, b, c, d = st.columns(4)
    p_now = a.number_input("This month (PKR)", min_value=0.01, value=defaults[0], key=f"now_{key}")
    p_1 = b.number_input("1 month ago", min_value=0.01, value=defaults[1], key=f"p1_{key}")
    p_2 = c.number_input("2 months ago", min_value=0.01, value=defaults[2], key=f"p2_{key}")
    p_3 = d.number_input("3 months ago", min_value=0.01, value=defaults[3], key=f"p3_{key}")
    month_now = st.selectbox("This month's number (1 = January)", list(range(1, 13)),
                             index=month_default - 1, key=f"month_{key}")

    try:
        price, pct = predict_next(bundle, item, city, p_now, p_1, p_2, p_3, month_now)
    except ValueError as error:
        st.error(str(error))
        return

    st.subheader("Prediction")
    x, y = st.columns(2)
    x.metric("Predicted price next month", f"{price:,.1f} PKR")
    y.metric("Predicted change", f"{pct:+.1f}%")
    name = bundle[item]["model_name"]
    st.caption(f"Model used for {item}: {name} (winner of Student {owner_of(name)}). "
               f"Average test error about {bundle[item]['mae']:.1f} PKR.")

    show_advice(pct)                            # Student C's part
