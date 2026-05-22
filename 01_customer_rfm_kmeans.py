"""
01_customer_rfm_kmeans.py
-------------------------
Concept: Customer Segmentation using RFM (Recency, Frequency, Monetary) analysis.
Algorithm: K-Means Clustering
Aesthetics: Modern, beginner-friendly script with detailed comments and saved 3D visualization.

This program:
1. Generates a realistic customer RFM dataset.
2. Detects and removes outliers using the IQR (Interquartile Range) method.
3. Scales features to have equal importance (standardization).
4. Finds the optimal number of clusters using the Elbow Method.
5. Fits K-Means and saves a high-quality 3D scatter plot of the clusters.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure the plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Generating Simulated RFM Customer Dataset ---")
# Set a random seed for reproducibility
np.random.seed(42)

# Simulate 300 customers
# Recency: days since last purchase (lower is better, e.g., 1 to 100 days)
# Frequency: total number of purchases (higher is better, e.g., 1 to 50 purchases)
# Monetary Value: total spend (higher is better, e.g., $10 to $1000)
recency = np.random.exponential(scale=30, size=300) + 1
frequency = np.random.poisson(lam=10, size=300) + 1
monetary = frequency * np.random.normal(loc=50, scale=15, size=300) + np.random.exponential(scale=100, size=300)

df = pd.DataFrame({
    'CustomerID': range(1001, 1301),
    'Recency': recency,
    'Frequency': frequency,
    'Monetary': monetary
})

print(df.head())

print("\n--- Step 2: Removing Outliers (IQR Method) ---")
# Outliers can severely distort K-Means centroids, so we remove them.
# We will check outliers for Frequency and Monetary.
for col in ['Frequency', 'Monetary']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    # Filter the dataframe
    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

print(f"Dataset size after outlier removal: {len(df)}")

print("\n--- Step 3: Standardizing Features ---")
# K-Means uses Euclidean distance, which is sensitive to feature scales.
features = ['Recency', 'Frequency', 'Monetary']
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[features])

print("Features scaled successfully.")

print("\n--- Step 4: Elbow Method to Find Optimal Clusters (K) ---")
# WCSS (Within-Cluster Sum of Squares) measures how compact the clusters are.
wcss = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(scaled_features)
    wcss.append(kmeans.inertia_)

# Save the Elbow Plot
plt.figure(figsize=(8, 5))
plt.plot(k_range, wcss, marker='o', linestyle='--', color='#2e7d32')
plt.title('Elbow Method for Customer RFM Clustering', fontsize=14, fontweight='bold')
plt.xlabel('Number of Clusters (K)', fontsize=12)
plt.ylabel('WCSS (Inertia)', fontsize=12)
plt.grid(True, alpha=0.3)
elbow_plot_path = os.path.join('plots', '01_elbow_rfm.png')
plt.savefig(elbow_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_plot_path}'")

print("\n--- Step 5: Fitting K-Means with Optimal K (e.g., K=3) ---")
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_transform(scaled_features).argmin(axis=1) # or fit_predict

# Print out cluster statistics
cluster_summary = df.groupby('Cluster')[features].mean()
print("Average RFM metrics per cluster:")
print(cluster_summary)

print("\n--- Step 6: 3D Visualization of Clusters ---")
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Custom palette
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

for cluster_id in range(optimal_k):
    clustered_data = df[df['Cluster'] == cluster_id]
    ax.scatter(
        clustered_data['Recency'], 
        clustered_data['Frequency'], 
        clustered_data['Monetary'],
        c=colors[cluster_id], 
        label=f'Cluster {cluster_id}',
        s=50, 
        alpha=0.8,
        edgecolors='w'
    )

ax.set_title('Customer Segments (RFM Clustering)', fontsize=14, fontweight='bold')
ax.set_xlabel('Recency (Days)', fontsize=11)
ax.set_ylabel('Frequency (Orders)', fontsize=11)
ax.set_zlabel('Monetary ($)', fontsize=11)
ax.legend(loc='best')

# Adjust layout and save
scatter_3d_path = os.path.join('plots', '01_customer_segments_3d.png')
plt.savefig(scatter_3d_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"3D Scatter plot saved as '{scatter_3d_path}'")
print("\nProgram finished successfully!")
