import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

st.set_page_config(page_title="Hierarchical Clustering", layout="wide")

st.title("Hierarchical Clustering - Mall Customers")

# Get CSV path relative to app.py
BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "Mall_Customers.csv"

st.write("Dataset Path:", CSV_FILE)

# Check if file exists
if not CSV_FILE.exists():
    st.error(f"Dataset not found: {CSV_FILE}")
    st.stop()

# Load dataset
df = pd.read_csv(CSV_FILE)

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dendrogram
st.subheader("Dendrogram")

Z = linkage(X_scaled, method='ward')

fig, ax = plt.subplots(figsize=(12, 5))
dendrogram(Z, ax=ax)
ax.set_title("Hierarchical Clustering Dendrogram")
ax.set_xlabel("Customers")
ax.set_ylabel("Distance")

st.pyplot(fig)

# Number of clusters
n_clusters = st.slider("Number of Clusters", 2, 10, 5)

# Model
model = AgglomerativeClustering(
    n_clusters=n_clusters,
    linkage='ward'
)

clusters = model.fit_predict(X_scaled)

df["Cluster"] = clusters

# Visualization
st.subheader("Cluster Visualization")

fig2, ax2 = plt.subplots(figsize=(8, 6))

ax2.scatter(
    df['Annual Income (k$)'],
    df['Spending Score (1-100)'],
    c=df['Cluster']
)

ax2.set_xlabel("Annual Income (k$)")
ax2.set_ylabel("Spending Score (1-100)")
ax2.set_title("Customer Segments")

st.pyplot(fig2)

# Cluster Count
st.subheader("Cluster Distribution")
st.bar_chart(df["Cluster"].value_counts().sort_index())

# Output
st.subheader("Clustered Dataset")
st.dataframe(df)
