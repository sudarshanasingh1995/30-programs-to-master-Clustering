"""
17_employee_performance_kmeans.py
----------------------------------
Concept: HR Analytics - segmenting employees based on performance and training engagement.
Algorithm: K-Means Clustering + Scale Normalization
Aesthetics: Colorful scatter plot visualizing worker categories and centroid details.

This program:
1. Simulates employee records: Projects Completed per year and Training Hours completed.
2. Standardizes features to handle different units (projects count vs. hours).
3. Applies K-Means to identify distinct worker clusters.
4. Profiles clusters (e.g., "Highly productive self-starters", "Requires support", "Trained but low output").
5. Saves the final employee segment plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Employee Performance Data ---")
np.random.seed(2023)

# Simulating 180 employees:
# Group 1: High projects, low training (Natural high-performers: 15-22 projects, 5-15 training hours) - 50 employees
proj_a = np.random.normal(loc=18, scale=2, size=50)
train_a = np.random.normal(loc=12, scale=3, size=50)

# Group 2: Low projects, high training (Trained but struggling: 4-10 projects, 30-45 training hours) - 60 employees
proj_b = np.random.normal(loc=7, scale=1.5, size=60)
train_b = np.random.normal(loc=38, scale=4, size=60)

# Group 3: High projects, high training (Star employees: 18-25 projects, 35-50 training hours) - 70 employees
proj_c = np.random.normal(loc=22, scale=2.5, size=70)
train_c = np.random.normal(loc=42, scale=3.5, size=70)

# Combine datasets and ensure boundaries are logical (non-negative)
projects = np.clip(np.concatenate([proj_a, proj_b, proj_c]), 1, 40)
training_hours = np.clip(np.concatenate([train_a, train_b, train_c]), 0, 100)

df = pd.DataFrame({
    'EmployeeID': range(101, 101 + len(projects)),
    'Projects_Completed': np.round(projects),
    'Training_Hours': np.round(training_hours)
})

print(df.head())
X = df[['Projects_Completed', 'Training_Hours']].values

print("\n--- Step 2: Scaling Variables ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Determining Clusters via Elbow Method ---")
wcss = []
k_range = range(1, 8)
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(k_range, wcss, marker='o', color='#00bcd4')
plt.title('Elbow Plot: Employee Segments', fontsize=12, fontweight='bold')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '17_employee_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 4: Fitting K-Means (K=3) ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Segment_ID'] = kmeans.fit_predict(X_scaled)

# Calculate segment summaries
summary = df.groupby('Segment_ID')[['Projects_Completed', 'Training_Hours']].mean()
print("\nAverage Metrics per Employee Segment:")
print(summary)

print("\n--- Step 5: Visualizing Employee Segments ---")
plt.figure(figsize=(8, 6))

colors = ['#ff9800', '#4caf50', '#9c27b0']
labels = ['Experienced Producers (High Output, Low Training)', 
          'Trained Stars (High Output, High Training)', 
          'Struggling/Under Training (Low Output, High Training)']

for i in range(3):
    cluster_pts = df[df['Segment_ID'] == i]
    plt.scatter(
        cluster_pts['Projects_Completed'],
        cluster_pts['Training_Hours'],
        s=60,
        c=colors[i],
        label=labels[i],
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

# Plot centers
centroids_scaled = kmeans.cluster_centers_
centroids_original = scaler.inverse_transform(centroids_scaled)
plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    s=150,
    c='white',
    marker='h',
    edgecolors='black',
    linewidth=1.5,
    label='Segment Centroid'
)

plt.title('Employee Classification (HR Analytics)', fontsize=13, fontweight='bold')
plt.xlabel('Annual Projects Completed', fontsize=11)
plt.ylabel('Annual Training Hours', fontsize=11)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

scatter_path = os.path.join('plots', '17_employee_segments.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Employee segments plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
