"""
09_wholesale_customers_kmeans.py
---------------------------------
Concept: Clustering wholesale sales channels by product category spends.
Algorithm: K-Means Clustering + Log Transformation + IQR Outlier Filter
Aesthetics: Beginner-friendly subplots showing the distribution change during Log-transform.

This program:
1. Simulates realistic wholesale distributor transaction spends on 'Fresh' products vs. 'Grocery' products.
2. Demonstrates Log-Transformation (necessary when data has a massive positive skew).
3. Detects and filters multi-dimensional outliers using the IQR method.
4. Uses K-Means with the Elbow method to segment distributors.
5. Saves a comparative log-transformation plot and a scatter plot of final distributor categories.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Generating Skewed Wholesale Spend Data ---")
np.random.seed(99)

# Wholesale data typically follows a log-normal distribution (lots of small customers, few giant distributors)
fresh_spend = np.random.lognormal(mean=9.2, sigma=0.8, size=200)
grocery_spend = np.random.lognormal(mean=8.5, sigma=0.9, size=200)

df = pd.DataFrame({
    'MerchantID': range(1, 201),
    'Fresh_Annual_Spend': fresh_spend,
    'Grocery_Annual_Spend': grocery_spend
})

print("Raw spends summary (highly skewed):")
print(df[['Fresh_Annual_Spend', 'Grocery_Annual_Spend']].describe())

print("\n--- Step 2: Visualizing Skewness and applying Log Transformation ---")
# Log transforming normalizes highly skewed distributions so K-Means (Euclidean distance) works correctly.
df_log = pd.DataFrame()
df_log['MerchantID'] = df['MerchantID']
df_log['Fresh_Annual_Spend_Log'] = np.log(df['Fresh_Annual_Spend'])
df_log['Grocery_Annual_Spend_Log'] = np.log(df['Grocery_Annual_Spend'])

# Save log transform comparison figure
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(df['Fresh_Annual_Spend'], bins=30, color='#e74c3c', edgecolor='k', alpha=0.7)
axes[0].set_title('Raw Fresh Spends (Skewed)', fontweight='bold')
axes[0].set_xlabel('Spend ($)')

axes[1].hist(df_log['Fresh_Annual_Spend_Log'], bins=20, color='#2ecc71', edgecolor='k', alpha=0.7)
axes[1].set_title('Log Transformed Fresh Spends (Normalized)', fontweight='bold')
axes[1].set_xlabel('Log Spend ($)')

log_comparison_path = os.path.join('plots', '09_log_transform_comparison.png')
plt.savefig(log_comparison_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Log comparison plot saved as '{log_comparison_path}'")

print("\n--- Step 3: Outlier Removal using IQR on Log Data ---")
cleaned_log = df_log.copy()
for col in ['Fresh_Annual_Spend_Log', 'Grocery_Annual_Spend_Log']:
    Q1 = cleaned_log[col].quantile(0.25)
    Q3 = cleaned_log[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    cleaned_log = cleaned_log[(cleaned_log[col] >= lower_bound) & (cleaned_log[col] <= upper_bound)]

print(f"Cleaned log-data size: {len(cleaned_log)} (Removed {len(df_log) - len(cleaned_log)} outlier merchants)")

print("\n--- Step 4: Standardization and K-Means Elbow Analysis ---")
X = cleaned_log[['Fresh_Annual_Spend_Log', 'Grocery_Annual_Spend_Log']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
k_range = range(1, 10)
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(k_range, wcss, marker='o', color='#8e44ad')
plt.title('Elbow Plot for Wholesale Spend Clustering', fontsize=12, fontweight='bold')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '09_wholesale_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 5: Fitting final K-Means (K=3) and Visualizing ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
cleaned_log['Cluster'] = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(8, 6))
colors = ['#f39c12', '#2c3e50', '#27ae60']
labels = ['Bulk Grocery / Low Fresh', 'Small Scale Distributors', 'Bulk Fresh / Low Grocery']

for i in range(3):
    cluster_pts = cleaned_log[cleaned_log['Cluster'] == i]
    # We plot back in original dollar units by applying exponential to log-values
    plt.scatter(
        np.exp(cluster_pts['Fresh_Annual_Spend_Log']),
        np.exp(cluster_pts['Grocery_Annual_Spend_Log']),
        s=50,
        c=colors[i],
        label=labels[i],
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

plt.title('Wholesale Merchant Classification (Log-Scales Visual)', fontsize=13, fontweight='bold')
plt.xlabel('Annual Fresh Spend ($)', fontsize=11)
plt.ylabel('Annual Grocery Spend ($)', fontsize=11)
# Use log scale axes for visualization of wide-range spends
plt.xscale('log')
plt.yscale('log')
plt.legend(loc='best')
plt.grid(True, which="both", ls="--", alpha=0.2)

final_scatter_path = os.path.join('plots', '09_wholesale_merchant_clusters.png')
plt.savefig(final_scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Wholesale clusters plot saved as '{final_scatter_path}'")
print("\nProgram finished successfully!")
