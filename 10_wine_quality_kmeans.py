"""
10_wine_quality_kmeans.py
-------------------------
Concept: Clustering wine cultivars using real chemical attributes.
Algorithm: K-Means Clustering + Centroid Evaluation
Aesthetics: Elegant, clear explanation of chemical-profile clusters compared to ground-truth labels.

This program:
1. Loads the real Wine dataset from Scikit-Learn.
2. Extracts two high-variance variables: 'Alcohol' and 'Proline' (an amino acid found in wine).
3. Evaluates optimal clusters using the Elbow Curve.
4. Performs K-Means clustering (K=3) to group different wine cultivars.
5. Computes cluster centers and maps them against actual wine classes (cultivars).
6. Saves the Elbow plot and the clustered Scatter Plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, adjusted_rand_score

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Loading Real Wine Dataset ---")
wine = load_wine()
X_full = wine.data
y_true = wine.target
feature_names = wine.feature_names
target_names = wine.target_names

print(f"Loaded Wine dataset: {X_full.shape[0]} samples and {X_full.shape[1]} features.")
print(f"Feature Names: {list(feature_names)}")
print(f"True Cultivar Classes: {list(target_names)}")

# Create a DataFrame for visualization purposes
df = pd.DataFrame(X_full, columns=feature_names)
df['TrueClass'] = y_true

# We will select 'alcohol' and 'proline' for 2D clustering and easy visualization
selected_features = ['alcohol', 'proline']
X = df[selected_features].values
print(f"\nClustering using features: {selected_features}")
print(df[selected_features].head())

print("\n--- Step 2: Scaling Selected Features ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Finding Optimal K (Elbow Method) ---")
wcss = []
k_values = range(1, 10)
for k in k_values:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(k_values, wcss, marker='D', linestyle='-', color='#7f00ff')
plt.title('Elbow Plot for Wine Attributes Clustering', fontsize=12, fontweight='bold')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '10_wine_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 4: Fitting K-Means with K=3 ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Calculate Rand Index
ari = adjusted_rand_score(y_true, df['Cluster'])
print(f"Adjusted Rand Index comparing K-Means clusters to true wine cultivars: {ari:.4f}")

# Group summaries
centroids_scaled = kmeans.cluster_centers_
centroids_original = scaler.inverse_transform(centroids_scaled)
print("\nCluster Centroids (Original Metric Units):")
for i, centroid in enumerate(centroids_original):
    print(f"Cluster {i}: Alcohol = {centroid[0]:.2f}%, Proline = {centroid[1]:.2f} mg/L")

print("\n--- Step 5: Visualizing Wine Clusters and Centers ---")
plt.figure(figsize=(8, 6))
colors = ['#c0392b', '#2980b9', '#27ae60']
labels = ['Cluster 0 (Mid Alcohol / Low Proline)', 
          'Cluster 1 (High Alcohol / High Proline)', 
          'Cluster 2 (Mid Alcohol / Mid Proline)']

for i in range(3):
    cluster_points = df[df['Cluster'] == i]
    plt.scatter(
        cluster_points['alcohol'],
        cluster_points['proline'],
        s=60,
        c=colors[i],
        label=labels[i],
        alpha=0.75,
        edgecolors='k',
        linewidth=0.5
    )

# Plot Centroids
plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    s=250,
    c='yellow',
    marker='*',
    edgecolors='black',
    linewidth=1.5,
    label='Centroids (Average Attributes)'
)

plt.title('K-Means Clustering of Wine: Alcohol vs. Proline', fontsize=13, fontweight='bold')
plt.xlabel('Alcohol (%)', fontsize=11)
plt.ylabel('Proline (mg/L)', fontsize=11)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

scatter_path = os.path.join('plots', '10_wine_clusters.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Wine clusters plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
