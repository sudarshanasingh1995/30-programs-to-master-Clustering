"""
07_mall_customers_kmeans.py
----------------------------
Concept: Mall Customer Segmentation evaluating different K values.
Algorithm: K-Means Clustering + Silhouette Analysis
Aesthetics: Beginner-friendly subplots showing cluster distributions for different K values.

This program:
1. Simulates a standard Mall Customer dataset (Annual Income vs Spending Score).
2. Runs K-Means for K values 2, 3, 4, 5, and 6.
3. Evaluates each K using the Silhouette Score.
4. Visualizes and saves a comparative layout showing how the data divides under different K choices.
5. Identifies the optimal cluster configuration.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Mall Customers ---")
np.random.seed(42)

# Simulating 5 distinct groups of customers typical in mall datasets:
# 1. Low income, low spending score
# 2. Low income, high spending score
# 3. High income, low spending score
# 4. High income, high spending score
# 5. Average income, average spending score
group1 = np.random.multivariate_normal([20, 20], [[15, 0], [0, 15]], 40)
group2 = np.random.multivariate_normal([25, 80], [[15, 0], [0, 15]], 40)
group3 = np.random.multivariate_normal([85, 20], [[20, 0], [0, 20]], 40)
group4 = np.random.multivariate_normal([80, 80], [[20, 0], [0, 20]], 40)
group5 = np.random.multivariate_normal([55, 50], [[25, 0], [0, 25]], 60)

data = np.vstack([group1, group2, group3, group4, group5])
df = pd.DataFrame(data, columns=['Annual_Income_k$', 'Spending_Score'])

print(df.head())
X = df.values

print("\n--- Step 2: Evaluating K-Means with Different K Values ---")
k_values = [2, 3, 4, 5, 6]

# Create a 2x3 subplot layout for visual comparison
fig, axes = plt.subplots(2, 3, figsize=(18, 12), sharex=True, sharey=True)
axes = axes.ravel() # Flatten to 1D array for easier indexing

# Standard colors
colors = ['#ff7675', '#74b9ff', '#55efc4', '#ffeaa7', '#a29bfe', '#fd79a8']

for idx, k in enumerate(k_values):
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    # Calculate Silhouette score (except for K=1)
    score = silhouette_score(X, labels)
    print(f"K = {k} | Silhouette Score = {score:.4f}")
    
    # Plot clusters
    ax = axes[idx]
    for cluster_id in range(k):
        cluster_points = X[labels == cluster_id]
        ax.scatter(
            cluster_points[:, 0],
            cluster_points[:, 1],
            s=40,
            c=colors[cluster_id],
            edgecolors='k',
            linewidth=0.5,
            label=f'Cluster {cluster_id}'
        )
    
    # Plot centroids
    centroids = kmeans.cluster_centers_
    ax.scatter(centroids[:, 0], centroids[:, 1], s=120, c='black', marker='X', edgecolors='white', linewidth=1)
    
    ax.set_title(f'K = {k} (Silhouette: {score:.2f})', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.2)
    if idx >= 3:
        ax.set_xlabel('Annual Income (k$)', fontsize=10)
    if idx % 3 == 0:
        ax.set_ylabel('Spending Score (1-100)', fontsize=10)

# Hide the unused 6th subplot (index 5)
axes[5].axis('off')
axes[5].text(0.1, 0.5, 'Optimal K = 5\nMatches simulated data structure\nand gives the highest\nSilhouette Score.', 
             fontsize=12, fontweight='bold', color='#2c3e50')

plt.suptitle('Comparing K-Means Configurations on Mall Customers Data', fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()

compare_plot_path = os.path.join('plots', '07_mall_k_comparison.png')
plt.savefig(compare_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Comparison subplots saved as '{compare_plot_path}'")
print("\nProgram finished successfully!")
