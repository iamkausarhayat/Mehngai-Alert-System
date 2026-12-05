"""
ui/advice_box.py  (Student C: the advice message box on Menu 3)

Takes the predicted % change, asks give_advice() for the verdict,
and shows it in a coloured box.
"""

import streamlit as st

from src.advice import give_advice, THRESHOLD, BUY, WAIT


def show_advice(change_pct):
    verdict, message = give_advice(change_pct)

    st.subheader("Advice")
    if verdict == BUY:
        st.success(f"**{verdict}**  \n{message}")       # green
    elif verdict == WAIT:
        st.warning(f"**{verdict}**  \n{message}")       # yellow
    else:
        st.info(f"**{verdict}**  \n{message}")          # blue
    st.caption(f"Rule: a predicted change of more than {THRESHOLD:g}% up or down counts as a big change.")
