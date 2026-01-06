import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Country Clustering", page_icon="🌍")
st.title("🌍 Country Classification using Hierarchical Clustering")

df = pd.read_csv("data/country_data.csv")

numeric_df = df.select_dtypes(include=['int64', 'float64'])

scaler = StandardScaler()
scaled_data = scaler.fit_transform(numeric_df)

st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

st.subheader("🌳 Dendrogram")
linked = linkage(scaled_data, method='ward')

fig, ax = plt.subplots(figsize=(12, 5))
dendrogram(linked, ax=ax)
st.pyplot(fig)
