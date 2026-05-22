"""
14_vehicle_specs_hierarchical.py
---------------------------------
Concept: Clustering car specifications to identify vehicle segments (e.g. Sports cars vs Economy).
Algorithm: Agglomerative Hierarchical Clustering (comparing linkage methods)
Aesthetics: Beginner-friendly, twin subplots comparing Ward linkage vs. Complete linkage.

This program:
1. Simulates realistic vehicle specifications (Horsepower vs Fuel Economy - MPG).
2. Scales the features to prevent scaling bias.
3. Builds and compares two Dendrograms: Ward Linkage (minimizes variance) and Complete Linkage (minimizes maximum distance).
4. Fits Hierarchical Clustering and maps vehicles into groups.
5. Saves a dual dendrogram plot and the final grouped scatter plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Car Specifications ---")
np.random.seed(111)

# Group 1: Economy cars (Low horsepower: 70-120, High MPG: 30-45)
hp_econ = np.random.normal(loc=95, scale=12, size=40)
mpg_econ = np.random.normal(loc=37, scale=3, size=40)

# Group 2: SUVs / Mid-size (Medium horsepower: 150-220, Medium MPG: 20-28)
hp_mid = np.random.normal(loc=185, scale=15, size=55)
mpg_mid = np.random.normal(loc=23, scale=2, size=55)

# Group 3: Sports / Muscle cars (High horsepower: 300-450, Low MPG: 12-18)
hp_sport = np.random.normal(loc=360, scale=30, size=35)
mpg_sport = np.random.normal(loc=15, scale=2, size=35)

# Combine datasets and clip bounds
hp = np.clip(np.concatenate([hp_econ, hp_mid, hp_sport]), 50, 600)
mpg = np.clip(np.concatenate([mpg_econ, mpg_mid, mpg_sport]), 8, 60)

df = pd.DataFrame({
    'CarID': range(1, len(hp) + 1),
    'Horsepower': hp,
    'MPG': mpg
})

print(df.head())
X = df[['Horsepower', 'MPG']].values

print("\n--- Step 2: Standardizing Data ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Comparing Linkage Methods on Dendrograms ---")
# Ward linkage vs Complete linkage
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Ward Linkage
Z_ward = sch.linkage(X_scaled, method='ward')
sch.dendrogram(Z_ward, ax=ax1, no_labels=True)
ax1.set_title('Ward Linkage Dendrogram\n(Minimizes variance inside clusters)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Distance')

# Complete Linkage
Z_complete = sch.linkage(X_scaled, method='complete')
sch.dendrogram(Z_complete, ax=ax2, no_labels=True)
ax2.set_title('Complete Linkage Dendrogram\n(Minimizes maximum pairwise distance)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Distance')

dendrogram_path = os.path.join('plots', '14_vehicle_dendrogram_comparison.png')
plt.savefig(dendrogram_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Dendrogram comparison plot saved as '{dendrogram_path}'")

print("\n--- Step 4: Grouping Vehicles (n_clusters = 3) ---")
hc = AgglomerativeClustering(n_clusters=3, linkage='ward')
df['Cluster'] = hc.fit_predict(X_scaled)

print("\nNumber of cars in each cluster:")
print(df['Cluster'].value_counts())

print("\n--- Step 5: Visualizing Vehicle Specs Clusters ---")
plt.figure(figsize=(8, 6))
colors = ['#2ecc71', '#e74c3c', '#3498db']
labels = ['Economy Cars (Low HP, High MPG)', 
          'Sports & Luxury (High HP, Low MPG)', 
          'SUVs & Crossovers (Mid HP, Mid MPG)']

for i in range(3):
    cluster_pts = df[df['Cluster'] == i]
    plt.scatter(
        cluster_pts['Horsepower'],
        cluster_pts['MPG'],
        s=60,
        c=colors[i],
        label=labels[i],
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

plt.title('Vehicle Segments via Hierarchical Clustering', fontsize=13, fontweight='bold')
plt.xlabel('Horsepower (HP)', fontsize=11)
plt.ylabel('Fuel Economy (MPG)', fontsize=11)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

scatter_path = os.path.join('plots', '14_vehicle_clusters.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Vehicle clusters plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
