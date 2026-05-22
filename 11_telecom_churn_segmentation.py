"""
11_telecom_churn_segmentation.py
---------------------------------
Concept: Telecom Customer churn risk profiling.
Algorithm: K-Means Clustering + Standardization
Aesthetics: Beginner-friendly, scatter plot of tenure vs. monthly charges with customer profiles.

This program:
1. Simulates a telecom customer dataset containing Tenure (months with carrier) and Monthly Charges.
2. Scales/standardizes the variables.
3. Finds the optimal K using the Elbow method.
4. Performs K-Means clustering.
5. Interprets the profiles (e.g. high-value long-term, high-risk high-charge new customers, low-cost budget).
6. Saves the Elbow plot and the clustered Scatter Plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Telecom Customer Usage Data ---")
np.random.seed(42)

# Simulating 250 customer profiles
# Group 1: New customers with expensive plans (Low tenure: 1-12 months, High charges: $80-$120)
tenure_1 = np.random.uniform(1, 12, size=80)
charges_1 = np.random.normal(loc=95, scale=8, size=80)

# Group 2: Loyal customers with premium plans (High tenure: 48-72 months, High charges: $90-$125)
tenure_2 = np.random.uniform(48, 72, size=90)
charges_2 = np.random.normal(loc=105, scale=10, size=90)

# Group 3: Basic/Budget plan users (Mid-to-high tenure: 12-60 months, Low charges: $20-$45)
tenure_3 = np.random.uniform(12, 60, size=80)
charges_3 = np.random.normal(loc=30, scale=5, size=80)

# Combine datasets
tenure = np.concatenate([tenure_1, tenure_2, tenure_3])
charges = np.concatenate([charges_1, charges_2, charges_3])

df = pd.DataFrame({
    'CustomerID': range(10001, 10251),
    'Tenure_Months': np.round(tenure),
    'Monthly_Charges_USD': np.round(charges, 2)
})

print(df.head())
X = df[['Tenure_Months', 'Monthly_Charges_USD']].values

print("\n--- Step 2: Standardizing Data ---")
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
plt.plot(k_values, wcss, marker='o', linestyle='-', color='#009688')
plt.title('Elbow Plot: Telecom Customer Profiles', fontsize=12, fontweight='bold')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '11_telecom_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 4: Fitting K-Means (K=3) ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Summary of clusters
summary = df.groupby('Cluster')[['Tenure_Months', 'Monthly_Charges_USD']].mean()
print("\nAverage Customer Profiles by Cluster:")
print(summary)

print("\n--- Step 5: Visualizing Customer Clusters ---")
plt.figure(figsize=(8, 6))
colors = ['#d32f2f', '#1976d2', '#388e3c']
labels = ['Cluster 0 (High Spend, High Churn Risk - New)', 
          'Cluster 1 (High Spend, High Loyalty - VIP)', 
          'Cluster 2 (Low Spend, Budget Users)']

for i in range(3):
    cluster_pts = df[df['Cluster'] == i]
    plt.scatter(
        cluster_pts['Tenure_Months'],
        cluster_pts['Monthly_Charges_USD'],
        s=50,
        c=colors[i],
        label=labels[i],
        alpha=0.75,
        edgecolors='k',
        linewidth=0.5
    )

plt.title('Telecom Customer Segments (Tenure vs. Monthly Charges)', fontsize=13, fontweight='bold')
plt.xlabel('Tenure (Months)', fontsize=11)
plt.ylabel('Monthly Charges ($)', fontsize=11)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

scatter_path = os.path.join('plots', '11_telecom_clusters.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Telecom clusters plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
