"""
18_bank_marketing_profiles.py
-----------------------------
Concept: Bank Customer Profiling for marketing campaigns.
Algorithm: K-Means Clustering + Robust Outlier Handling (Log Transform)
Aesthetics: Beginner-friendly step-by-step layout, saving an elegant scatter plot.

This program:
1. Simulates bank customer attributes: Age and Bank Balance.
2. Standardizes age and applies log transform to highly skewed balances.
3. Uses K-Means with the Elbow method to segment customers.
4. Profiles clusters (e.g. Young low-balance, Wealthy middle-aged, Retired high-savings).
5. Saves the final classification plot to the plots directory.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Bank Customer Demographics & Balance ---")
np.random.seed(8)

# Simulating 200 bank customers
# Profile 1: Young people with low balance (Age: 18-30, Balance: $100 - $3000)
age_young = np.random.normal(loc=24, scale=3, size=70)
bal_young = np.random.exponential(scale=1000, size=70) + 100

# Profile 2: Working professionals with mid-high balance (Age: 35-50, Balance: $8000 - $50000)
age_pro = np.random.normal(loc=43, scale=5, size=85)
bal_pro = np.random.exponential(scale=15000, size=85) + 8000

# Profile 3: Seniors with substantial savings (Age: 60-75, Balance: $30000 - $150000)
age_senior = np.random.normal(loc=67, scale=4, size=45)
bal_senior = np.random.exponential(scale=40000, size=45) + 30000

# Combine datasets and ensure bounds are realistic
age = np.clip(np.concatenate([age_young, age_pro, age_senior]), 18, 90)
balance = np.clip(np.concatenate([bal_young, bal_pro, bal_senior]), 10, None)

df = pd.DataFrame({
    'CustomerID': range(5001, 5201),
    'Age': np.round(age),
    'Bank_Balance': np.round(balance, 2)
})

print(df.head())

print("\n--- Step 2: Log Transforming and Standardizing Features ---")
# Bank balances span orders of magnitude (highly skewed). Standard normalization alone is not enough.
# Applying natural log to balance makes it normal-like.
df['Log_Balance'] = np.log(df['Bank_Balance'])

X = df[['Age', 'Log_Balance']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Finding K using Elbow Curve ---")
wcss = []
k_range = range(1, 8)
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(k_range, wcss, marker='D', color='#3f51b5')
plt.title('Elbow Plot: Bank Marketing Segments', fontsize=12, fontweight='bold')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '18_bank_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 4: Fitting K-Means (K=3) ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# View summaries in original dollar units
summary = df.groupby('Cluster')[['Age', 'Bank_Balance']].mean()
print("\nAverage Bank Customer Profiles:")
print(summary)

print("\n--- Step 5: Visualizing Bank Customer Segments ---")
plt.figure(figsize=(8, 6))

colors = ['#ff5722', '#2196f3', '#4caf50']
labels = ['Young Spenders (Low Balance)', 
          'Retirees/Seniors (High Balance)', 
          'Mid-Aged Professionals (Mid Balance)']

for i in range(3):
    cluster_pts = df[df['Cluster'] == i]
    plt.scatter(
        cluster_pts['Age'],
        cluster_pts['Bank_Balance'],
        s=55,
        c=colors[i],
        label=labels[i],
        alpha=0.75,
        edgecolors='k',
        linewidth=0.5
    )

plt.title('Bank Customer Segmentation (Marketing Campaign)', fontsize=13, fontweight='bold')
plt.xlabel('Age (Years)', fontsize=11)
plt.ylabel('Bank Balance ($)', fontsize=11)
# Use log scale for Y axis to handle large variation in balances
plt.yscale('log')
plt.legend(loc='best')
plt.grid(True, which="both", ls="--", alpha=0.15)

scatter_path = os.path.join('plots', '18_bank_clusters.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Bank segments plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
