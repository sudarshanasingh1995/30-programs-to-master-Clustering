"""
08_student_marks_hierarchical.py
---------------------------------
Concept: Hierarchical Clustering of multi-subject student marks.
Algorithm: Agglomerative Hierarchical Clustering (using Scipy for dendrogram, Sklearn for labels)
Aesthetics: Dendrogram visualization with a horizontal cluster-cut line, and cluster heatmap.

This program:
1. Simulates marks of 80 students across four subjects: Math, Physics, English, and History.
2. Generates distinct student profiles (e.g. STEM-oriented vs. Humanities-oriented vs. Balanced).
3. Normalizes/scales the dataset.
4. Performs hierarchical linkage and plots a dendrogram.
5. Adds a threshold line on the dendrogram to visually explain how cutting at a height partitions the students.
6. Clusters students into 3 groups and visualizes their subject-average profiles via a clean heatmap.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Student Subject Grades ---")
np.random.seed(7)

# We define three student archetypes:
# Archetype 1: STEM lovers (High Math/Physics, Low-to-Mid English/History) - 30 students
math_stem = np.random.normal(loc=85, scale=6, size=30)
phys_stem = np.random.normal(loc=88, scale=5, size=30)
engl_stem = np.random.normal(loc=50, scale=8, size=30)
hist_stem = np.random.normal(loc=48, scale=8, size=30)

# Archetype 2: Humanities lovers (Low Math/Physics, High English/History) - 30 students
math_hum = np.random.normal(loc=45, scale=8, size=30)
phys_hum = np.random.normal(loc=42, scale=7, size=30)
engl_hum = np.random.normal(loc=88, scale=5, size=30)
hist_hum = np.random.normal(loc=85, scale=6, size=30)

# Archetype 3: Balanced/Average (Average in all subjects) - 20 students
math_bal = np.random.normal(loc=65, scale=7, size=20)
phys_bal = np.random.normal(loc=63, scale=6, size=20)
engl_bal = np.random.normal(loc=67, scale=7, size=20)
hist_bal = np.random.normal(loc=66, scale=6, size=20)

# Combine and clip to [0, 100]
df = pd.DataFrame({
    'StudentID': range(1, 81),
    'Math': np.clip(np.concatenate([math_stem, math_hum, math_bal]), 0, 100),
    'Physics': np.clip(np.concatenate([phys_stem, phys_hum, phys_bal]), 0, 100),
    'English': np.clip(np.concatenate([engl_stem, engl_hum, engl_bal]), 0, 100),
    'History': np.clip(np.concatenate([hist_stem, hist_hum, hist_bal]), 0, 100)
})

print("Dataset sample:")
print(df.head())

# Features to cluster
subject_cols = ['Math', 'Physics', 'English', 'History']
X = df[subject_cols].values

print("\n--- Step 2: Standardizing Grades ---")
# Scaling features to standard normal distribution
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Hierarchical Linking & Dendrogram Visualization ---")
plt.figure(figsize=(10, 6))

# Linkage computation
Z = sch.linkage(X_scaled, method='ward')

# Plot Dendrogram
sch.dendrogram(Z, labels=df['StudentID'].values, leaf_rotation=90, leaf_font_size=8)

# Add a horizontal line to indicate the threshold cut height (e.g., height = 6.5)
cut_height = 6.5
plt.axhline(y=cut_height, color='r', linestyle='--', linewidth=1.5, label=f'Threshold Cut (Height = {cut_height})')

plt.title('Dendrogram for Student Subject Groupings', fontsize=14, fontweight='bold')
plt.xlabel('Student ID', fontsize=12)
plt.ylabel('Ward Euclidean Distance', fontsize=12)
plt.legend(loc='best')
plt.grid(False)

dendrogram_path = os.path.join('plots', '08_student_dendrogram.png')
plt.savefig(dendrogram_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Student dendrogram saved as '{dendrogram_path}'")

print("\n--- Step 4: Fitting Agglomerative Clustering (3 groups) ---")
# Cut height corresponds to 3 major branches
hc = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage='ward')
df['Cluster'] = hc.fit_predict(X_scaled)

print("\nNumber of students clustered in each group:")
print(df['Cluster'].value_counts())

print("\n--- Step 5: Visualizing Cluster Performance Profiles via Heatmap ---")
cluster_profile = df.groupby('Cluster')[subject_cols].mean()
print("\nAverage Subject Scores by Cluster:")
print(cluster_profile)

plt.figure(figsize=(8, 5))
# Heatmap of cluster profiles
sns.heatmap(cluster_profile, annot=True, cmap='YlGnBu', fmt=".1f", linewidths=.5, cbar_kws={'label': 'Average Score (%)'})
plt.title('Student Archetypes: Average Subject Marks by Cluster', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Subjects', fontsize=11)
plt.ylabel('Student Cluster Group', fontsize=11)

# Customize cluster group names for the heatmap
plt.yticks(ticks=[0.5, 1.5, 2.5], labels=['STEM Enthusiasts', 'Humanities Enthusiasts', 'Balanced Learners'], rotation=0)

heatmap_path = os.path.join('plots', '08_student_cluster_heatmap.png')
plt.savefig(heatmap_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Cluster profile heatmap saved as '{heatmap_path}'")
print("\nProgram finished successfully!")
