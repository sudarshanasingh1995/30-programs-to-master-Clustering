"""
20_online_course_engagement.py
-------------------------------
Concept: Student engagement analysis in online e-learning platforms.
Algorithm: K-Means Clustering + Centroid Profiling
Aesthetics: Beginner-friendly, saving scatter plot with custom labels.

This program:
1. Simulates student platform engagement metrics (Video Watch Time in minutes vs. Quizzes Completed).
2. Normalizes features.
3. Finds the optimal K using the Elbow method.
4. Groups students into clusters: "Passive Watchers", "High Achievers", "Inactive Students".
5. Prints summary statistics and saves the classification plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Online Course Engagement ---")
np.random.seed(12)

# Simulating 200 students:
# Group 1: Passive Watchers (High video time: 300-600 mins, Low quizzes: 0-3) - 70 students
watch_1 = np.random.normal(loc=450, scale=60, size=70)
quiz_1 = np.random.normal(loc=1.5, scale=0.8, size=70)

# Group 2: High Achievers (High video time: 400-700 mins, High quizzes: 8-10) - 75 students
watch_2 = np.random.normal(loc=550, scale=70, size=75)
quiz_2 = np.random.normal(loc=9.0, scale=0.8, size=75)

# Group 3: Inactive Students (Low video time: 20-150 mins, Low quizzes: 0-2) - 55 students
watch_3 = np.random.normal(loc=80, scale=30, size=55)
quiz_3 = np.random.normal(loc=0.8, scale=0.6, size=55)

# Combine and clip to logical boundaries
video_watch = np.clip(np.concatenate([watch_1, watch_2, watch_3]), 0, 1000)
quizzes = np.clip(np.concatenate([quiz_1, quiz_2, quiz_3]), 0, 10)

df = pd.DataFrame({
    'StudentID': range(1, len(quizzes) + 1),
    'Watch_Time_Mins': np.round(video_watch),
    'Quizzes_Completed': np.round(quizzes)
})

print(df.head())
X = df[['Watch_Time_Mins', 'Quizzes_Completed']].values

print("\n--- Step 2: Scaling Variables ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Determining K using Elbow Method ---")
wcss = []
k_range = range(1, 8)
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(k_range, wcss, marker='o', color='#3f51b5')
plt.title('Elbow Plot: Online Learner Engagement', fontsize=12, fontweight='bold')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '20_online_engagement_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 4: Fitting K-Means (K=3) ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Engagement_Cluster'] = kmeans.fit_predict(X_scaled)

# Summary
summary = df.groupby('Engagement_Cluster')[['Watch_Time_Mins', 'Quizzes_Completed']].mean()
print("\nAverage Engagement Metrics by Cluster:")
print(summary)

print("\n--- Step 5: Visualizing Learner Clusters ---")
plt.figure(figsize=(8, 6))

colors = ['#ff9800', '#9c27b0', '#009688']
labels = ['Passive Watchers (High video, Low quizzes)', 
          'Inactive Students (Low video, Low quizzes)', 
          'Active Achievers (High video, High quizzes)']

# Map clusters based on centroids to match labels
for i in range(3):
    cluster_pts = df[df['Engagement_Cluster'] == i]
    plt.scatter(
        cluster_pts['Watch_Time_Mins'],
        cluster_pts['Quizzes_Completed'],
        s=55,
        c=colors[i],
        label=labels[i],
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

# Centroids
centroids_scaled = kmeans.cluster_centers_
centroids_original = scaler.inverse_transform(centroids_scaled)
plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    s=150,
    c='yellow',
    marker='o',
    edgecolors='black',
    linewidth=1.2,
    label='Cluster Centroids'
)

plt.title('E-learning Platform Engagement Segments', fontsize=13, fontweight='bold')
plt.xlabel('Video Watch Time (Minutes)', fontsize=11)
plt.ylabel('Quizzes Completed (Count)', fontsize=11)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

scatter_path = os.path.join('plots', '20_online_engagement_clusters.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Engagement clusters plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
