"""
06_credit_card_spend_outliers.py
---------------------------------
Concept: Credit card customer profiling, isolating extreme outliers before clustering.
Algorithm: K-Means Clustering + IQR (Interquartile Range) Outlier Filter
Aesthetics: Beginner-friendly step-by-step layout, clean scatter plots of before and after outlier removal.

This program:
1. Simulates credit card transaction metrics (Monthly Spend vs Number of Transactions).
2. Introduces outlier customer accounts (e.g. extremely high spend, but few transactions - possibly corporate or fraudulent accounts).
3. Visualizes the dataset WITH outliers.
4. Identifies and removes outliers using the IQR statistical method.
5. Standardizes and clusters the cleaned data using K-Means.
6. Saves visual comparisons of "Raw Data" vs "Cleaned and Clustered Data".
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Credit Card Spenders ---")
np.random.seed(88)

# Simulating normal card holders
# Class 1: Casual spenders (Low monthly spend, low transaction count)
spend_1 = np.random.normal(loc=300, scale=80, size=100)
tx_1 = np.random.normal(loc=12, scale=3, size=100)

# Class 2: Active shoppers (Medium spend, high transaction count)
spend_2 = np.random.normal(loc=1200, scale=250, size=80)
tx_2 = np.random.normal(loc=35, scale=6, size=80)

# Class 3: High-end spenders (High spend, medium transaction count)
spend_3 = np.random.normal(loc=3500, scale=500, size=50)
tx_3 = np.random.normal(loc=20, scale=4, size=50)

# Simulating extreme outliers (e.g. business accounts, wholesale purchases, or potential frauds)
# Very high spend with extremely low transactions, or vice versa
outlier_spend = np.array([8500, 9200, 15000, 50, 80])
outlier_tx = np.array([2, 3, 1, 90, 85])

# Combine all data
spend = np.concatenate([spend_1, spend_2, spend_3, outlier_spend])
transactions = np.concatenate([tx_1, tx_2, tx_3, outlier_tx])

# Clip floor values to avoid negative values
spend = np.clip(spend, 10, None)
transactions = np.clip(transactions, 1, None)

df = pd.DataFrame({
    'CustomerID': range(1, len(spend) + 1),
    'Monthly_Spend': spend,
    'Transactions_Count': transactions
})

print(f"Total customers simulated: {len(df)}")
print(df.describe())

print("\n--- Step 2: Saving Visual of Data With Outliers ---")
plt.figure(figsize=(7, 5))
plt.scatter(df['Transactions_Count'], df['Monthly_Spend'], color='#7f8c8d', alpha=0.7, edgecolors='k')
plt.title('Credit Card Customer Data (With Outliers)', fontsize=12, fontweight='bold')
plt.xlabel('Transactions Count (per month)', fontsize=10)
plt.ylabel('Monthly Spend ($)', fontsize=10)
plt.grid(True, alpha=0.2)
raw_plot_path = os.path.join('plots', '06_raw_data_with_outliers.png')
plt.savefig(raw_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Raw data plot saved as '{raw_plot_path}'")

print("\n--- Step 3: Outlier Removal (IQR Method) ---")
# Let's remove outliers based on Monthly_Spend and Transactions_Count
cleaned_df = df.copy()

for col in ['Monthly_Spend', 'Transactions_Count']:
    Q1 = cleaned_df[col].quantile(0.25)
    Q3 = cleaned_df[col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    cleaned_df = cleaned_df[(cleaned_df[col] >= lower_bound) & (cleaned_df[col] <= upper_bound)]

print(f"Dataset size after removing outliers: {len(cleaned_df)} (Removed {len(df) - len(cleaned_df)} outliers)")

print("\n--- Step 4: Scaling and Clustering Cleaned Data ---")
X = cleaned_df[['Transactions_Count', 'Monthly_Spend']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# We expect 3 distinct customer groups inside the normal population
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
cleaned_df['Cluster'] = kmeans.fit_predict(X_scaled)

print("\n--- Step 5: Visualizing Cleaned & Clustered Data ---")
plt.figure(figsize=(8, 6))
colors = ['#1abc9c', '#3498db', '#e67e22']
labels = ['Casual Spenders', 'High-end Spenders', 'Active Shoppers']

for i in range(3):
    cluster_mask = cleaned_df['Cluster'] == i
    plt.scatter(
        cleaned_df[cluster_mask]['Transactions_Count'],
        cleaned_df[cluster_mask]['Monthly_Spend'],
        s=60,
        c=colors[i],
        label=labels[i],
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

# Calculate original centroids (inverse scale them back to original spend/tx ranges)
centroids_scaled = kmeans.cluster_centers_
centroids_original = scaler.inverse_transform(centroids_scaled)

plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    s=200,
    c='yellow',
    marker='o',
    edgecolors='black',
    linewidth=1.5,
    label='Cluster Centers'
)

plt.title('Credit Card Customer Segments (Outliers Removed)', fontsize=14, fontweight='bold')
plt.xlabel('Transactions Count (per month)', fontsize=12)
plt.ylabel('Monthly Spend ($)', fontsize=12)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

clean_plot_path = os.path.join('plots', '06_cleaned_and_clustered.png')
plt.savefig(clean_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Cleaned and clustered plot saved as '{clean_plot_path}'")
print("\nProgram finished successfully!")
