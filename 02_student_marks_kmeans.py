"""
02_student_marks_kmeans.py
-------------------------
Concept: Grouping students by their marks in different subjects (e.g., Math and Science).
Algorithm: K-Means Clustering
Aesthetics: Beginner-friendly, extensive comments, clean scatter plot highlighting cluster centers.

This program:
1. Simulates student exam grades for Math and Science (0 to 100).
2. Tries different K values and applies the Elbow Method to find optimal groups.
3. Fits the K-Means clustering model with the optimal K.
4. Highlights and visualizes the cluster centroids (the "typical" student profile for each group).
5. Saves the final classification plot to the plots directory.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Create the plots directory if it does not exist
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Student Exam Marks ---")
np.random.seed(15)

# We simulate 3 distinct groups of students:
# Group A: High Math, Low Science (e.g., programmers)
# Group B: Low Math, High Science (e.g., biologists)
# Group C: High in both or average
math_marks = np.concatenate([
    np.random.normal(loc=85, scale=6, size=50),
    np.random.normal(loc=35, scale=8, size=50),
    np.random.normal(loc=60, scale=7, size=60)
])

science_marks = np.concatenate([
    np.random.normal(loc=40, scale=8, size=50),
    np.random.normal(loc=80, scale=6, size=50),
    np.random.normal(loc=65, scale=7, size=60)
])

# Clip marks between 0 and 100 in case normal distribution goes out of bounds
math_marks = np.clip(math_marks, 0, 100)
science_marks = np.clip(science_marks, 0, 100)

df = pd.DataFrame({
    'StudentID': range(1, 161),
    'Math_Score': math_marks,
    'Science_Score': science_marks
})

print(df.head())

print("\n--- Step 2: Finding Optimal K (Elbow Method) ---")
# Extract scores as our training features
X = df[['Math_Score', 'Science_Score']].values

wcss = []
k_values = range(1, 9)
for k in k_values:
    # random_state keeps results identical between runs
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Save the elbow curve plot
plt.figure(figsize=(8, 5))
plt.plot(k_values, wcss, marker='s', linestyle='-', color='#1e88e5')
plt.title('Elbow Plot: Finding Optimal Student Groups', fontsize=14, fontweight='bold')
plt.xlabel('Number of Clusters (K)', fontsize=12)
plt.ylabel('WCSS (Inertia)', fontsize=12)
plt.grid(True, alpha=0.3)
elbow_path = os.path.join('plots', '02_elbow_student_marks.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 3: Running K-Means with Optimal K=3 ---")
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

# Display student counts in each group
print("Number of students per group:")
print(df['Cluster'].value_counts())

# Calculate average grades per group (Centroids)
centroids = kmeans.cluster_centers_
print("\nGroup Centroids (Average Math & Science scores per cluster):")
for i, center in enumerate(centroids):
    print(f"Cluster {i}: Math = {center[0]:.2f}, Science = {center[1]:.2f}")

print("\n--- Step 4: Visualizing Clusters and Centroids ---")
plt.figure(figsize=(8, 6))

colors = ['#e53935', '#43a047', '#ffb300']
labels = ['Math Specialists', 'Science Specialists', 'Average/Balanced Students']

for i in range(optimal_k):
    # Plot student marks belonging to each cluster
    plt.scatter(
        df[df['Cluster'] == i]['Math_Score'],
        df[df['Cluster'] == i]['Science_Score'],
        s=50,
        c=colors[i],
        label=labels[i],
        alpha=0.7,
        edgecolors='k',
        linewidth=0.5
    )

# Plot the cluster centers (centroids) as large black stars
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    s=250,
    c='black',
    marker='*',
    label='Cluster Centroids (Centers)',
    edgecolors='white',
    linewidth=1.5
)

plt.title('Student Mark Groupings (Math vs. Science)', fontsize=14, fontweight='bold')
plt.xlabel('Math Score (%)', fontsize=12)
plt.ylabel('Science Score (%)', fontsize=12)
plt.xlim(0, 105)
plt.ylim(0, 105)
plt.legend(loc='best', fontsize=10)
plt.grid(True, alpha=0.2)

# Save the final scatter plot
scatter_path = os.path.join('plots', '02_student_clusters.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Scatter plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
