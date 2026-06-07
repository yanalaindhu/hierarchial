import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Page Config
st.set_page_config(page_title="Hierarchical Clustering", layout="wide")

st.title("Hierarchical Clustering on Mall Customers Dataset")

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

st.subheader("Dataset")
st.dataframe(df.head())

# Select Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dendrogram
st.subheader("Dendrogram")

Z = linkage(X_scaled, method='ward')

fig, ax = plt.subplots(figsize=(12, 5))
dendrogram(Z)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Euclidean Distance")

st.pyplot(fig)

# Cluster Selection
n_clusters = st.slider(
    "Select Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)

# Agglomerative Clustering
hc = AgglomerativeClustering(
    n_clusters=n_clusters,
    metric='euclidean',
    linkage='ward'
)

clusters = hc.fit_predict(X_scaled)

df['Cluster'] = clusters

# Clustered Data
st.subheader("Clustered Dataset")
st.dataframe(df.head())

# Visualization
st.subheader("Cluster Visualization")

fig2, ax2 = plt.subplots(figsize=(8, 6))

scatter = ax2.scatter(
    df['Annual Income (k$)'],
    df['Spending Score (1-100)'],
    c=df['Cluster']
)

ax2.set_xlabel("Annual Income (k$)")
ax2.set_ylabel("Spending Score (1-100)")
ax2.set_title("Hierarchical Clustering Results")

st.pyplot(fig2)

# Cluster Count
st.subheader("Customers per Cluster")

cluster_count = df['Cluster'].value_counts().sort_index()

st.bar_chart(cluster_count)

# Download Result
csv = df.to_csv(index=False)

st.download_button(
    label="Download Clustered Dataset",
    data=csv,
    file_name="hierarchical_clustering_output.csv",
    mime="text/csv"
)