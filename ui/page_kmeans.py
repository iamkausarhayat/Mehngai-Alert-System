"""
ui/page_kmeans.py  (Student C: Menu 4 - K-means item groups)

Shows the elbow and silhouette charts, lets the user pick k,
and shows which items fall in which group.
"""

import matplotlib.pyplot as plt
import streamlit as st

from src.kmeans_module import (DEFAULT_K, item_features, elbow_data, plot_elbow,
                               cluster_items, describe_groups, plot_groups)


@st.cache_data
def _features(_df):
    return item_features(_df)


@st.cache_data
def _elbow(feat):
    return elbow_data(feat)


def _show(fig):
    st.pyplot(fig)
    plt.close(fig)


def show_kmeans_page(df):
    st.header("4. K-means item groups")
    st.write("K-means puts food items with similar price behaviour in the same group. "
             "We use three numbers for each item: average monthly change, volatility "
             "and seasonality.")

    feat = _features(df)
    st.subheader("Item features")
    st.dataframe(feat)

    st.subheader("How many groups? (elbow and silhouette)")
    ks, inertia, silhouette = _elbow(feat)
    _show(plot_elbow(ks, inertia, silhouette))
    st.caption("Look for the 'bend' in the elbow chart. A higher silhouette score "
               "means the groups are better separated.")

    k = st.slider("Number of groups (k)", min_value=min(ks), max_value=max(ks),
                  value=DEFAULT_K, key="kmeans_k")
    st.metric("Silhouette score for this k", f"{silhouette[ks.index(k)]:.3f}")

    groups = cluster_items(feat, k)
    st.subheader("Groups")
    st.caption("Group 1 is the calmest group. The last group has the most ups and downs.")
    st.dataframe(describe_groups(groups))
    _show(plot_groups(groups))
