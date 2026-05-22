"""
03_customer_spend_hierarchical.py
---------------------------------
Concept: Retail Customer Spend Analysis using Hierarchical Clustering.
Algorithm: Agglomerative Hierarchical Clustering (using SciPy & Scikit-Learn)
Aesthetics: Beginner-friendly explanation of Dendrograms, linkages, and cluster cuts.

This program:
1. Simulates an Annual Income vs. Spending Score dataset for 100 mall shoppers.
2. Uses SciPy to build and plot a Dendrogram (hierarchical tree diagram).
3. Evaluates hierarchical linkages (Ward's method).
4. Uses Scikit-Learn's AgglomerativeClustering to label the dataset.
5. Saves both the Dendrogram plot and the final cluster Scatter Plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
from sklearn.cluster import AgglomerativeClustering

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Mall Shopper Income & Spend Dataset ---")
np.random.seed(24)

# Annual Income (k$)
income = np.concatenate([
    np.random.normal(loc=15, scale=3, size=20),
    np.random.normal(loc=50, scale=8, size=40),
    np.random.normal(loc=80, scale=10, size=40)
])

# Spending Score (1-100)
spending_score = np.concatenate([
    np.random.normal(loc=80, scale=6, size=20),
    np.random.normal(loc=45, scale=8, size=40),
    np.random.normal(loc=15, scale=8, size=40)
])

# Ensure boundaries are realistic
income = np.clip(income, 10, 140)
spending_score = np.clip(spending_score, 1, 100)

df = pd.DataFrame({
    'ShopperID': range(1, 101),
    'Annual_Income_k$': income,
    'Spending_Score_1to100': spending_score
})

print(df.head())
X = df[['Annual_Income_k$', 'Spending_Score_1to100']].values

print("\n--- Step 2: Plotting Dendrogram to Find Ideal Number of Clusters ---")
# A Dendrogram shows how each sample is iteratively grouped together.
# 'ward' linkage minimizes the variance of the clusters being merged.
plt.figure(figsize=(10, 6))
dendrogram = sch.dendrogram(sch.linkage(X, method='ward'))
plt.title('Dendrogram for Hierarchical Shopper Clustering', fontsize=14, fontweight='bold')
plt.xlabel('Shoppers (Data point indices)', fontsize=12)
plt.ylabel('Euclidean Distances (Height of merge)', fontsize=12)
plt.grid(False)

dendrogram_path = os.path.join('plots', '03_dendrogram.png')
plt.savefig(dendrogram_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Dendrogram saved as '{dendrogram_path}'")
print("Tip: Find the tallest vertical lines that are not intercepted by any horizontal threshold line. That usually tells you the optimal cluster count!")

print("\n--- Step 3: Fitting Agglomerative Hierarchical Clustering (3 clusters) ---")
# We choose 3 clusters based on the main branches in the dendrogram
hc = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
df['Cluster'] = hc.fit_predict(X)

print("\nNumber of shoppers in each cluster:")
print(df['Cluster'].value_counts())

print("\n--- Step 4: Visualizing the Shopper Segments ---")
plt.figure(figsize=(8, 6))
colors = ['#8e44ad', '#3498db', '#e67e22']
labels = ['Low Income / High Spend', 'Medium Income / Medium Spend', 'High Income / Low Spend']

for i in range(3):
    plt.scatter(
        df[df['Cluster'] == i]['Annual_Income_k$'],
        df[df['Cluster'] == i]['Spending_Score_1to100'],
        s=60,
        c=colors[i],
        label=labels[i],
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

plt.title('Shopper Profiles using Hierarchical Clustering', fontsize=14, fontweight='bold')
plt.xlabel('Annual Income (k$)', fontsize=12)
plt.ylabel('Spending Score (1-100)', fontsize=12)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

scatter_path = os.path.join('plots', '03_hierarchical_shopper_scatter.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Hierarchical scatter plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
