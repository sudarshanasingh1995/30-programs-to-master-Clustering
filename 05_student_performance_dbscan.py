"""
05_student_performance_dbscan.py
---------------------------------
Concept: Clustering students by study hours vs. exam score.
Algorithm: DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
Aesthetics: Beginner-friendly explanation of core points, border points, and noise/outliers.

This program:
1. Simulates student data of Study Hours (per week) vs. Exam Score (0 to 100).
2. Generates some extreme outlier students (e.g. studied 2 hours and got 95%, studied 35 hours and got 20%).
3. Standardizes features for density computation.
4. Fits DBSCAN with custom epsilon (eps) and min_samples parameters.
5. Automatically isolates outlier students (marked as noise: -1) from the main clusters.
6. Saves a scatter plot showing density clusters and highlighted outliers.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Study Hours vs. Exam Scores ---")
np.random.seed(33)

# Core groups:
# Cluster 1: Low study hours (5-15 hrs), low-to-mid scores (40-60)
study_1 = np.random.normal(loc=10, scale=2, size=50)
score_1 = np.random.normal(loc=50, scale=5, size=50)

# Cluster 2: High study hours (25-35 hrs), high scores (80-95)
study_2 = np.random.normal(loc=30, scale=3, size=50)
score_2 = np.random.normal(loc=88, scale=4, size=50)

# Outliers/Noise:
# Outlier A: High study hours, very low score
study_out_a = np.array([32, 28, 35])
score_out_a = np.array([25, 30, 20])

# Outlier B: Low study hours, very high score
study_out_b = np.array([3, 5, 2])
score_out_b = np.array([92, 95, 88])

# Concatenate all data points
study_hours = np.concatenate([study_1, study_2, study_out_a, study_out_b])
scores = np.concatenate([score_1, score_2, score_out_a, score_out_b])

# Clip bounds
study_hours = np.clip(study_hours, 1, 40)
scores = np.clip(scores, 0, 100)

df = pd.DataFrame({
    'StudentID': range(1, len(scores) + 1),
    'Study_Hours_Per_Week': study_hours,
    'Exam_Score': scores
})

print(df.tail(10)) # Look at the outliers at the bottom of the table
X = df[['Study_Hours_Per_Week', 'Exam_Score']].values

print("\n--- Step 2: Standardizing Data ---")
# DBSCAN is highly sensitive to parameter scaling since it uses distance thresholds.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Fitting DBSCAN Clustering ---")
# eps: maximum distance between two samples for one to be considered as in the neighborhood of the other.
# min_samples: number of samples in a neighborhood for a point to be considered as a core point.
dbscan = DBSCAN(eps=0.4, min_samples=4)
df['Cluster'] = dbscan.fit_predict(X_scaled)

# DBSCAN labels outliers as -1
num_clusters = len(set(df['Cluster'])) - (1 if -1 in df['Cluster'] else 0)
num_outliers = list(df['Cluster']).count(-1)

print(f"Detected {num_clusters} main density clusters.")
print(f"Detected {num_outliers} outlier students (labeled as noise -1).")

print("\nOutliers Profile:")
print(df[df['Cluster'] == -1])

print("\n--- Step 4: Visualizing Density Clusters and Outliers ---")
plt.figure(figsize=(9, 6))

# Plot normal clusters
unique_clusters = set(df['Cluster'])
colors = ['#2ecc71', '#3498db', '#f1c40f', '#9b59b6']

for cluster_id in unique_clusters:
    if cluster_id == -1:
        # We will plot outliers separately for custom aesthetics
        continue
    
    cluster_mask = df['Cluster'] == cluster_id
    plt.scatter(
        df[cluster_mask]['Study_Hours_Per_Week'],
        df[cluster_mask]['Exam_Score'],
        s=60,
        c=colors[cluster_id % len(colors)],
        label=f'Cluster {cluster_id} (Normal)',
        edgecolors='k',
        linewidth=0.5
    )

# Plot outliers (labeled as -1) as large red X marks
outlier_mask = df['Cluster'] == -1
plt.scatter(
    df[outlier_mask]['Study_Hours_Per_Week'],
    df[outlier_mask]['Exam_Score'],
    s=100,
    c='#e74c3c',
    marker='X',
    label='Outliers / Noise (Student Anomalies)',
    edgecolors='black',
    linewidth=0.5
)

plt.title('DBSCAN: Student Clustering by Study Hours & Scores', fontsize=14, fontweight='bold')
plt.xlabel('Study Hours (Per Week)', fontsize=12)
plt.ylabel('Exam Score (%)', fontsize=12)
plt.xlim(0, 42)
plt.ylim(0, 105)
plt.legend(loc='lower right')
plt.grid(True, alpha=0.2)

# Save plot
dbscan_plot_path = os.path.join('plots', '05_dbscan_student_performance.png')
plt.savefig(dbscan_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"DBSCAN visualization plot saved as '{dbscan_plot_path}'")
print("\nProgram finished successfully!")
