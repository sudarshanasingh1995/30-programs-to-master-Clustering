"""
04_iris_kmeans_vs_hierarchical.py
---------------------------------
Concept: Clustering comparison on the classic real-world Iris dataset.
Algorithms: K-Means vs. Agglomerative Hierarchical Clustering
Aesthetics: Beginner-friendly, detailed comparison metrics, dual subplot visualization.

This program:
1. Loads the classic Iris flower dataset directly from scikit-learn.
2. Extracts flower features (sepal length, sepal width, petal length, petal width).
3. Standardizes the features.
4. Fits K-Means (K=3) and Hierarchical (3 clusters) algorithms.
5. Computes Adjusted Rand Index (ARI) to measure how well the clusters align with actual Iris species.
6. Saves a dual-subplot plot comparing the two algorithms visually.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Loading Real Iris Dataset ---")
iris = load_iris()
X = iris.data
y_true = iris.target # True species: Setosa, Versicolor, Virginica
feature_names = iris.feature_names
target_names = iris.target_names

print(f"Loaded Iris dataset with {X.shape[0]} samples and {X.shape[1]} features.")
print(f"Features: {feature_names}")
print(f"Target Species: {target_names}")

# Let's put X in a pandas dataframe to inspect it
df = pd.DataFrame(X, columns=feature_names)
df['True_Species'] = y_true

print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\n--- Step 2: Preprocessing (Feature Standardization) ---")
# Scaling features so that sepal/petal measurements are on the same scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Fitting K-Means (K=3) ---")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

print("\n--- Step 4: Fitting Agglomerative Hierarchical Clustering (3 clusters) ---")
hierarchical = AgglomerativeClustering(n_clusters=3, linkage='ward')
hier_labels = hierarchical.fit_predict(X_scaled)

print("\n--- Step 5: Comparing Performance Metrics ---")
# Adjusted Rand Index (ARI) evaluates how similar the clusters are to the true classes.
# 1.0 means perfect match, 0.0 means random labeling.
ari_kmeans = adjusted_rand_score(y_true, kmeans_labels)
ari_hier = adjusted_rand_score(y_true, hier_labels)

# Silhouette score measures how close each point is to its own cluster compared to other clusters.
# Range is [-1, 1], higher is better.
sil_kmeans = silhouette_score(X_scaled, kmeans_labels)
sil_hier = silhouette_score(X_scaled, hier_labels)

print(f"K-Means:   Adjusted Rand Index = {ari_kmeans:.4f} | Silhouette Score = {sil_kmeans:.4f}")
print(f"Hierarchical: Adjusted Rand Index = {ari_hier:.4f} | Silhouette Score = {sil_hier:.4f}")

print("\n--- Step 6: Visualizing the Comparison ---")
# We will plot using Petal Length and Petal Width as they provide clear separation
petal_length_col = X[:, 2]
petal_width_col = X[:, 3]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

# Plot K-Means Results
colors = ['#ff7675', '#74b9ff', '#55efc4']
for cluster_id in range(3):
    ax1.scatter(
        petal_length_col[kmeans_labels == cluster_id],
        petal_width_col[kmeans_labels == cluster_id],
        s=60, c=colors[cluster_id], edgecolors='k', linewidth=0.5,
        label=f'Cluster {cluster_id}'
    )
ax1.set_title(f'K-Means Clustering (ARI = {ari_kmeans:.2f})', fontsize=12, fontweight='bold')
ax1.set_xlabel('Petal Length (cm)', fontsize=10)
ax1.set_ylabel('Petal Width (cm)', fontsize=10)
ax1.legend()
ax1.grid(True, alpha=0.2)

# Plot Hierarchical Results
for cluster_id in range(3):
    ax2.scatter(
        petal_length_col[hier_labels == cluster_id],
        petal_width_col[hier_labels == cluster_id],
        s=60, c=colors[cluster_id], edgecolors='k', linewidth=0.5,
        label=f'Cluster {cluster_id}'
    )
ax2.set_title(f'Hierarchical Clustering (ARI = {ari_hier:.2f})', fontsize=12, fontweight='bold')
ax2.set_xlabel('Petal Length (cm)', fontsize=10)
ax2.legend()
ax2.grid(True, alpha=0.2)

plt.suptitle('K-Means vs. Hierarchical Clustering on Iris Dataset', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()

# Save comparison image
comparison_path = os.path.join('plots', '04_kmeans_vs_hierarchical.png')
plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Comparison plot saved as '{comparison_path}'")
print("\nProgram finished successfully!")
